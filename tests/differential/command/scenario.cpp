// BarraCUDA
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// SPDX-License-Identifier: GPL-3.0-or-later

#include "scenario.hpp"

#include <sys/resource.h>
#include <sys/time.h>

#include <algorithm>
#include <array>
#include <bit>
#include <cinttypes>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <map>
#include <memory>
#include <type_traits>
#include <vector>

#include "fortran/io_probe.hpp"
#include "support/modules_bridge.hpp"

namespace barracuda::differential::command {
namespace {

namespace fs = std::filesystem;

static_assert(std::is_trivially_copyable_v<model::Ocpcomm1>);
static_assert(std::is_trivially_copyable_v<model::Ocpcomm2>);
static_assert(std::is_trivially_copyable_v<model::Ocpcomm3>);
static_assert(std::is_trivially_copyable_v<model::Ocpcomm4>);

// One byte, in hexadecimal unless it is printable ASCII other than the
// backslash and the brackets that mark runs.
std::string escaped_byte(char c) {
    const auto byte = static_cast<unsigned char>(c);
    if (byte < 0x20U || byte >= 0x7FU || c == '\\' || c == '[' || c == ']') {
        std::array<char, 8> hex{};
        (void)std::snprintf(hex.data(), hex.size(), "\\x%02X", static_cast<unsigned>(byte));
        return hex.data();
    }
    return {c};
}

// Text in quotes, with runs of eight or more equal bytes as [<count>*<byte>].
std::string escaped(std::string_view text) {
    constexpr std::size_t shortest_run = 8;
    std::string out = "'";
    std::size_t i = 0;
    while (i < text.size()) {
        std::size_t run = 1;
        while (i + run < text.size() && text[i + run] == text[i]) {
            ++run;
        }
        if (run >= shortest_run) {
            out += "[" + std::to_string(run) + "*" + escaped_byte(text[i]) + "]";
        } else {
            for (std::size_t j = 0; j < run; ++j) {
                out += escaped_byte(text[i]);
            }
        }
        i += run;
    }
    return out + "'";
}

// What OCPINI and RDINIT leave in the module variables the reader uses.
void defaults(model::Modules& m) {
    auto& c1 = m.ocpcomm1;
    c1.comid = "$";
    c1.tabc = "\t";
    c1.kar = ";";
    c1.karnr = model::Ocpcomm1::lineln + 1;
    c1.eltype = "USED";
    c1.blank = "    ";
    auto& c4 = m.ocpcomm4;
    c4.inputf = 31;
    c4.printf = 16;
    c4.prtest = 16;
    c4.screen = 6;
    c4.maxerr = 1;
    m.m_parall.iammaster = true;
}

void write_file(const fs::path& path, std::string_view bytes) {
    std::ofstream file(path, std::ios::binary);
    file.write(bytes.data(), static_cast<std::streamsize>(bytes.size()));
}

template <typename T>
void put(std::string& report, const T& value) {
    const auto bytes = std::bit_cast<std::array<char, sizeof(T)>>(value);
    report.append(bytes.data(), bytes.size());
}

template <typename T>
bool get(std::string_view& report, T& value) {
    std::array<char, sizeof(T)> bytes{};
    if (report.copy(bytes.data(), bytes.size()) != bytes.size()) {
        return false;
    }
    value = std::bit_cast<T>(bytes);
    report.remove_prefix(sizeof(T));
    return true;
}

// The report a child leaves for the parent: its outputs and its OCPCOMM
// state.
std::string report_of(const Outputs& outputs, const model::Modules& m) {
    std::string report;
    put(report, outputs.text().size());
    report += outputs.text();
    put(report, m.ocpcomm1);
    put(report, m.ocpcomm2);
    put(report, m.ocpcomm3);
    put(report, m.ocpcomm4);
    return report;
}

// What one side leaves behind.
struct Side {
    io::Exit exit;
    bool reported = false;
    std::string outputs;
    // Only the OCPCOMM modules come from the child.
    std::unique_ptr<model::Modules> state = std::make_unique<model::Modules>();
    std::map<std::string, std::string> files;
};

bool read_report(std::string_view report, Side& side) {
    std::size_t size = 0;
    if (!get(report, size) || report.size() < size) {
        return false;
    }
    side.outputs = std::string(report.substr(0, size));
    report.remove_prefix(size);
    return get(report, side.state->ocpcomm1) && get(report, side.state->ocpcomm2) &&
           get(report, side.state->ocpcomm3) && get(report, side.state->ocpcomm4) && report.empty();
}

// A side that runs away, as a perturbed port may, fails the test instead of
// hanging it or filling the disk: SIGPROF kills it after two seconds of CPU
// time, which no scenario comes near, and SIGXFSZ when it writes more than
// 4 MiB to a file, without a core dump.
void limit_runaway() {
    constexpr itimerval cpu{.it_interval = {}, .it_value = {.tv_sec = 2, .tv_usec = 0}};
    (void)::setitimer(ITIMER_PROF, &cpu, nullptr);
    constexpr rlim_t file_size = rlim_t{4} << 20U;
    constexpr rlimit file{.rlim_cur = file_size, .rlim_max = file_size};
    (void)::setrlimit(RLIMIT_FSIZE, &file);
    constexpr rlimit core{.rlim_cur = 0, .rlim_max = 0};
    (void)::setrlimit(RLIMIT_CORE, &core);
}

Side run(const Scenario& scenario, const fs::path& dir, bool port) {
    fs::create_directories(dir);
    const fs::path report = dir.string() + ".report";
    Side side;
    side.exit = io::run_child([&] {
        limit_runaway();
        fs::current_path(dir);
        const auto m = std::make_unique<model::Modules>();
        defaults(*m);
        if (scenario.setup) {
            scenario.setup(*m);
        }
        write_file("fort." + std::to_string(m->ocpcomm4.inputf), scenario.input);
        Outputs outputs;
        if (port) {
            fortran::Io io;
            scenario.port(*m, io, outputs);
        } else {
            store(*m);
            scenario.swan(outputs);
            load(*m);
        }
        write_file(report, report_of(outputs, *m));
    });
    if (fs::exists(report)) {
        side.reported = read_report(io::file_bytes(report.string()), side);
    }
    for (const fs::directory_entry& entry : fs::directory_iterator(dir)) {
        if (entry.is_regular_file()) {
            side.files[entry.path().filename().string()] = io::file_bytes(entry.path().string());
        }
    }
    return side;
}

// EXPECT_EQ for texts, which shows only the neighbourhood of the first
// difference when they are too long to show in full.
void expect_equal_text(const std::string& port, const std::string& swan,
                       const std::string& context) {
    constexpr std::size_t longest_shown = std::size_t{64} << 10U;
    if (port.size() <= longest_shown && swan.size() <= longest_shown) {
        EXPECT_EQ(port, swan) << context;
        return;
    }
    if (port == swan) {
        return;
    }
    const std::size_t at =
        static_cast<std::size_t>(std::ranges::mismatch(port, swan).in1 - port.begin());
    constexpr std::size_t around = 512;
    const std::size_t from = at > around ? at - around : 0;
    ADD_FAILURE() << context << "\nThe port's " << port.size() << " bytes and SWAN's "
                  << swan.size() << " first differ at byte " << at << "; from byte " << from
                  << ":\nport: " << escaped(std::string_view(port).substr(from, 2 * around))
                  << "\nswan: " << escaped(std::string_view(swan).substr(from, 2 * around));
}

// The start of a text, enough to show why a side failed.
std::string_view head(std::string_view text) {
    constexpr std::size_t shown = 4096;
    return text.substr(0, shown);
}

std::vector<std::string> names(const std::map<std::string, std::string>& files) {
    std::vector<std::string> list;
    list.reserve(files.size());
    for (const auto& file : files) {
        list.push_back(file.first);
    }
    return list;
}

}  // namespace

void Outputs::line(std::string_view name, std::string_view value) {
    text_ += name;
    text_ += " = ";
    text_ += value;
    text_ += '\n';
}

void Outputs::add(std::string_view name, int value) {
    line(name, std::to_string(value));
}

void Outputs::add(std::string_view name, float value) {
    std::array<char, 48> text{};
    (void)std::snprintf(text.data(), text.size(), "%.9g [%08" PRIx32 "]",
                        static_cast<double>(value), std::bit_cast<std::uint32_t>(value));
    line(name, text.data());
}

void Outputs::add(std::string_view name, double value) {
    std::array<char, 64> text{};
    (void)std::snprintf(text.data(), text.size(), "%.17g [%016" PRIx64 "]", value,
                        std::bit_cast<std::uint64_t>(value));
    line(name, text.data());
}

void Outputs::add(std::string_view name, bool value) {
    line(name, value ? "T" : "F");
}

void Outputs::add(std::string_view name, std::string_view value) {
    line(name, escaped(value));
}

void add_item(Outputs& outputs, const model::Modules& m) {
    const auto& c1 = m.ocpcomm1;
    outputs.add("KAR", c1.kar);
    outputs.add("KARNR", c1.karnr);
    outputs.add("ELTYPE", c1.eltype);
    outputs.add("ELTEXT", c1.eltext);
    outputs.add("ELINT", c1.elint);
    outputs.add("ELREAL", c1.elreal);
    outputs.add("KEYWRD", c1.keywrd);
    outputs.add("LENCST", c1.lencst);
    outputs.add("CHGVAL", c1.chgval);
}

namespace {

model::Modules& reference_copy() {
    static const auto state = std::make_unique<model::Modules>();
    load(*state);
    return *state;
}

}  // namespace

const model::Modules& reference_state() {
    return reference_copy();
}

void change_reference(const std::function<void(model::Modules&)>& change) {
    model::Modules& state = reference_copy();
    change(state);
    store(state);
}

void ScenarioTest::SetUp() {
    const ::testing::TestInfo* info = ::testing::UnitTest::GetInstance()->current_test_info();
    root_ = fs::read_symlink("/proc/self/exe").parent_path() / "command_test" /
            (std::string(info->test_suite_name()) + "." + info->name());
    fs::remove_all(root_);
    fs::create_directories(root_);
}

void ScenarioTest::TearDown() {
    // command_test/ stays: tests in other processes may be creating their
    // directories in it.
    fs::remove_all(root_);
}

void ScenarioTest::expect_same(const Scenario& scenario, std::string_view what) {
    const fs::path dir = root_ / std::to_string(++count_);
    const Side swan = run(scenario, dir / "swan", false);
    const Side port = run(scenario, dir / "port", true);
    const std::string context = std::string(what) + "\ninput: " + escaped(scenario.input);

    EXPECT_EQ(port.exit.status, swan.exit.status) << context << "\nport:\n"
                                                  << head(port.exit.err) << "\nswan:\n"
                                                  << head(swan.exit.err);
    expect_equal_text(io::runtime_error_message(port.exit.err),
                      io::runtime_error_message(swan.exit.err), context);
    expect_equal_text(port.exit.out, swan.exit.out, context);
    EXPECT_EQ(port.reported, swan.reported) << context;
    if (port.reported && swan.reported) {
        expect_equal_text(port.outputs, swan.outputs, context);
        std::string differing;
        for (const std::string& line : differences(*swan.state, *port.state)) {
            differing += line + "\n";
        }
        EXPECT_EQ(differing, "") << context;
    }
    EXPECT_EQ(names(port.files), names(swan.files)) << context;
    for (const auto& [name, bytes] : swan.files) {
        const auto found = port.files.find(name);
        if (found != port.files.end()) {
            expect_equal_text(found->second, bytes, describe(context, "\nfile: ", name));
        }
    }
    fs::remove_all(dir);
}

}  // namespace barracuda::differential::command
