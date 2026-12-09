// BarraCUDA
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// SPDX-License-Identifier: GPL-3.0-or-later

#include "session.hpp"

#include <fcntl.h>
#include <sys/resource.h>
#include <sys/time.h>
#include <sys/wait.h>
#include <unistd.h>

#include <algorithm>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <memory>
#include <string>
#include <utility>

#include "command/inkeyw.hpp"
#include "command/nwline.hpp"
#include "fortran/io_probe.hpp"
#include "support/modules_bridge.hpp"

extern "C" void swinit_(int* inerr);

extern "C" void nwline_();

extern "C" void inkeyw_(const char* kont, const char* csta, std::size_t kont_len,
                        std::size_t csta_len);

namespace barracuda::differential::command {
namespace {

namespace fs = std::filesystem;

// The units the sessions use: the command file is fort.31, and PRINT and the
// test output go to fort.16.
constexpr int kInputUnit = 31;
constexpr int kPrintUnit = 16;
constexpr int kScreenUnit = 6;
// The units SWINIT connects, as kSwaninit gives them.
constexpr int kSwinitInputUnit = 3;
constexpr int kSwinitPrintUnit = 4;

// The swaninit file for SWINIT: INPUTF 3 reads the empty INPUT, no PRINT
// file is opened, and SCREEN is PRINTF, so that SWINIT writes its banner to
// fort.4 in its own directory and nothing on standard output.
constexpr std::string_view kSwaninit =
    "    4                                   version of initialisation file\n"
    "Delft University of Technology          name of institute\n"
    "    3                                   command file ref. number\n"
    "INPUT                                   command file name\n"
    "    4                                   print file ref. number\n"
    "                                        print file name\n"
    "    4                                   test file ref. number\n"
    "                                        test file name\n"
    "    4                                   screen ref. number\n"
    "99999                                   highest file ref. number\n"
    "$                                       comment identifier\n"
    "\t                                       TAB character\n"
    "\\                                       dir sep char in input file\n"
    "/                                       dir sep char replacing previous one\n"
    "    1                                   default time coding option\n";

void write_file(const fs::path& path, std::string_view bytes) {
    if (path.has_parent_path()) {
        fs::create_directories(path.parent_path());
    }
    std::ofstream file(path, std::ios::binary);
    file.write(bytes.data(), static_cast<std::streamsize>(bytes.size()));
}

// A side that runs away, as a perturbed port may, fails the test instead of
// hanging it or filling the disk: SIGPROF kills it after ten seconds of CPU
// time, which no session comes near, and SIGXFSZ when it writes more than
// 16 MiB to a file, without a core dump.
void limit_runaway() {
    constexpr itimerval cpu{.it_interval = {}, .it_value = {.tv_sec = 10, .tv_usec = 0}};
    (void)::setitimer(ITIMER_PROF, &cpu, nullptr);
    constexpr rlim_t file_size = rlim_t{16} << 20U;
    constexpr rlimit file{.rlim_cur = file_size, .rlim_max = file_size};
    (void)::setrlimit(RLIMIT_FSIZE, &file);
    constexpr rlimit core{.rlim_cur = 0, .rlim_max = 0};
    (void)::setrlimit(RLIMIT_CORE, &core);
}

// SWINIT in init as SWMAIN calls it, then the session's units and changes,
// on both SWAN's module variables and m.
void start(const Session& session, const fs::path& init, model::Modules& m) {
    fs::create_directories(init);
    fs::current_path(init);
    write_file("swaninit", kSwaninit);
    write_file("INPUT", "");
    // SWMAIN sets the error levels and ITRACE before SWINIT, which leaves
    // them alone. A test that ran earlier in this process may have stored
    // others, such as an error level at which STPNOW stops every session.
    load(m);
    m.ocpcomm4.leverr = 0;
    m.ocpcomm4.maxerr = 1;
    m.ocpcomm4.itrace = 0;
    store(m);
    int inerr = 0;
    swinit_(&inerr);
    if (inerr != 0) {
        (void)std::fprintf(stderr, "SWINIT failed with INERR %d\n", inerr);
        std::exit(1);
    }
    // The port starts with no unit connected, so SWAN does too.
    (void)io::reference_close(kSwinitInputUnit);
    (void)io::reference_close(kSwinitPrintUnit);
    load(m);
    m.ocpcomm4.inputf = kInputUnit;
    m.ocpcomm4.printf = kPrintUnit;
    m.ocpcomm4.prtest = kPrintUnit;
    m.ocpcomm4.screen = kScreenUnit;
    if (session.setup) {
        session.setup(m);
    }
    store(m);
}

// The session's files in the working directory dir.
void enter(const Session& session, const fs::path& dir) {
    fs::create_directories(dir);
    fs::current_path(dir);
    write_file("fort." + std::to_string(kInputUnit), session.input);
    for (const auto& [name, bytes] : session.files) {
        write_file(name, bytes);
    }
}

// SWAN's routine from the start the port had, in its own process and in dir,
// and the differences between the state it leaves and the port's in report.
void check_state(const Session& session, const model::Modules& port, const fs::path& dir,
                 const fs::path& report) {
    const pid_t pid = ::fork();
    if (pid == 0) {
        const int null = ::open("/dev/null", O_WRONLY | O_CLOEXEC);
        if (null >= 0) {
            (void)::dup2(null, STDOUT_FILENO);
            (void)::dup2(null, STDERR_FILENO);
        }
        limit_runaway();
        enter(session, dir);
        Outputs ignored;
        session.swan(ignored);
        const auto swan = std::make_unique<model::Modules>();
        load(*swan);
        std::string text;
        for (const std::string& line : differences(*swan, port)) {
            text += line + "\n";
        }
        write_file(report, text);
        // Without the exit handlers, which would write SWAN's buffers again.
        ::_exit(0);
    }
    int status = 0;
    (void)::waitpid(pid, &status, 0);
}

// Every directory and file under dir, by path relative to it; a directory's
// path ends with a slash.
std::map<std::string, std::string> tree(const fs::path& dir) {
    std::map<std::string, std::string> entries;
    for (const fs::directory_entry& entry : fs::recursive_directory_iterator(dir)) {
        const std::string name = fs::relative(entry.path(), dir).string();
        if (entry.is_directory()) {
            entries[name + "/"] = "";
        } else {
            entries[name] = io::file_bytes(entry.path().string());
        }
    }
    return entries;
}

// What one side leaves behind.
struct Side {
    io::Exit exit;
    bool reported = false;
    std::string outputs;
    // The port's side: whether SWAN's check run reported, and the
    // differences it found.
    bool checked = false;
    std::string state;
    std::map<std::string, std::string> files;
};

Side run(const Session& session, const fs::path& dir, bool port) {
    const fs::path work = dir / (port ? "port" : "swan");
    const fs::path init = dir / (port ? "port.init" : "swan.init");
    const fs::path report = dir / (port ? "port.report" : "swan.report");
    const fs::path state = dir / "state.report";
    Side side;
    side.exit = io::run_child([&] {
        limit_runaway();
        const auto m = std::make_unique<model::Modules>();
        start(session, init, *m);
        enter(session, work);
        Outputs outputs;
        if (port) {
            {
                fortran::Io io;
                session.port(*m, io, outputs);
            }
            write_file(report, outputs.text());
            check_state(session, *m, dir / "check", state);
        } else {
            session.swan(outputs);
            write_file(report, outputs.text());
        }
    });
    if (fs::exists(report)) {
        side.reported = true;
        side.outputs = io::file_bytes(report.string());
    }
    if (port && fs::exists(state)) {
        side.checked = true;
        side.state = io::file_bytes(state.string());
    }
    if (fs::exists(work)) {
        side.files = tree(work);
    }
    return side;
}

// Text in quotes, as Outputs shows it.
std::string escaped(std::string_view text) {
    Outputs outputs;
    outputs.add("", text);
    std::string shown = outputs.text().substr(3);
    shown.pop_back();
    return shown;
}

// EXPECT_EQ for texts, which shows only the neighbourhood of the first
// difference when they are too long to show in full.
void expect_equal_text(const std::string& port, const std::string& swan,
                       const std::string& context) {
    constexpr std::size_t longest_shown = std::size_t{16} << 10U;
    if (port.size() <= longest_shown && swan.size() <= longest_shown) {
        EXPECT_EQ(port, swan) << context;
        return;
    }
    if (port == swan) {
        return;
    }
    const auto at = static_cast<std::size_t>(std::ranges::mismatch(port, swan).in1 - port.begin());
    constexpr std::size_t around = 512;
    const std::size_t from = at > around ? at - around : 0;
    ADD_FAILURE() << context << "\nThe port's " << port.size() << " bytes and SWAN's "
                  << swan.size() << " first differ at byte " << at << "; from byte " << from
                  << ":\nport: " << escaped(std::string_view(port).substr(from, 2 * around))
                  << "\nswan: " << escaped(std::string_view(swan).substr(from, 2 * around));
}

std::string head(std::string_view text) {
    constexpr std::size_t shown = 4096;
    return std::string(text.substr(0, shown));
}

std::string names(const std::map<std::string, std::string>& files) {
    std::string list;
    for (const auto& file : files) {
        list += file.first + "\n";
    }
    return list;
}

}  // namespace

Session command_lines(std::string input, std::function<void(model::Modules&)> setup,
                      std::function<void(int& found)> swan,
                      std::function<void(model::Modules&, fortran::Io&, bool& found)> port) {
    const auto commands = std::count(input.begin(), input.end(), '\n');
    return {.input = std::move(input),
            .setup = std::move(setup),
            .swan =
                [commands, routine = std::move(swan)](Outputs& out) {
                    for (std::ptrdiff_t command = 0; command < commands; ++command) {
                        nwline_();
                        inkeyw_("REQ", " ", 3, 1);
                        int found = 0;
                        routine(found);
                        out.add("FOUND", found != 0);
                        add_item(out, reference_state());
                    }
                },
            .port =
                [commands, routine = std::move(port)](model::Modules& m, fortran::Io& io,
                                                      Outputs& out) {
                    for (std::ptrdiff_t command = 0; command < commands; ++command) {
                        barracuda::swan::nwline(m, io);
                        barracuda::swan::inkeyw(m, io, "REQ", " ");
                        bool found = false;
                        routine(m, io, found);
                        out.add("FOUND", found);
                        add_item(out, m);
                    }
                }};
}

void SessionTest::SetUp() {
    const ::testing::TestInfo* info = ::testing::UnitTest::GetInstance()->current_test_info();
    root_ = fs::read_symlink("/proc/self/exe").parent_path() / "session_test" /
            (std::string(info->test_suite_name()) + "." + info->name());
    fs::remove_all(root_);
    fs::create_directories(root_);
}

void SessionTest::TearDown() {
    // session_test/ stays: tests in other processes may be creating their
    // directories in it.
    fs::remove_all(root_);
}

std::string SessionTest::initial(const std::function<std::string(const model::Modules&)>& extract) {
    const fs::path dir = root_ / "initial";
    const io::Exit exit = io::run_child([&] {
        limit_runaway();
        const auto m = std::make_unique<model::Modules>();
        start(Session{}, dir, *m);
        const std::string text = extract(*m);
        (void)std::fwrite(text.data(), 1, text.size(), stdout);
    });
    fs::remove_all(dir);
    EXPECT_EQ(exit.status, 0) << exit.err;
    return exit.out;
}

void SessionTest::expect_same(const Session& session, std::string_view what) {
    const fs::path dir = root_ / std::to_string(++count_);
    fs::create_directories(dir);
    const Side swan = run(session, dir, false);
    const Side port = run(session, dir, true);
    const std::string context = std::string(what) + "\ninput: " + escaped(session.input);
    // SWAN's side reports, stops, or ends with a runtime error; anything else,
    // such as SWINIT failing, means the session compares nothing.
    const bool swan_ran = swan.reported || swan.exit.status == 0 ||
                          swan.exit.err.find("Fortran runtime error: ") != std::string::npos;
    EXPECT_TRUE(swan_ran) << context << "\nSWAN's side did not run:\n" << head(swan.exit.err);
    EXPECT_EQ(port.exit.status, swan.exit.status) << context << "\nport:\n"
                                                  << head(port.exit.err) << "\nswan:\n"
                                                  << head(swan.exit.err);
    expect_equal_text(io::runtime_error_message(port.exit.err),
                      io::runtime_error_message(swan.exit.err), context);
    expect_equal_text(port.exit.out, swan.exit.out, context);
    EXPECT_EQ(port.reported, swan.reported) << context;
    if (port.reported && swan.reported) {
        expect_equal_text(port.outputs, swan.outputs, context);
        EXPECT_TRUE(port.checked) << context << "\nSWAN's check run did not finish";
        EXPECT_EQ(port.state, "") << context;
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
