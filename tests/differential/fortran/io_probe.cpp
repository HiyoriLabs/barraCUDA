// BarraCUDA
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// SPDX-License-Identifier: GPL-3.0-or-later

#include "io_probe.hpp"

#include <poll.h>
#include <sys/wait.h>
#include <unistd.h>

#include <array>
#include <bit>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iterator>
#include <sstream>
#include <utility>

extern "C" {
void io_probe_write_internal(const char* format, int format_len, int n, const int* types,
                             const int* ints, const float* reals, const double* doubles,
                             const char* text, int text_len, const int* first, const int* last,
                             int handled, char* record, int record_len, int* iostat, char* iomsg);
void io_probe_read_internal(const char* format, int format_len, int n, const int* types, int* ints,
                            float* reals, double* doubles, char* text, int text_len,
                            const int* first, const int* last, int handled, const char* record,
                            int record_len, int* iostat, char* iomsg);
void io_probe_write_unit(int unit, int rec, const char* format, int format_len, int n,
                         const int* types, const int* ints, const float* reals,
                         const double* doubles, const char* text, int text_len, const int* first,
                         const int* last, int handled, int* iostat, char* iomsg);
void io_probe_read_unit(int unit, int rec, const char* format, int format_len, int n,
                        const int* types, int* ints, float* reals, double* doubles, char* text,
                        int text_len, const int* first, const int* last, int handled, int* iostat,
                        char* iomsg);
void io_probe_open(int unit, int mask, const char* file, int file_len, const char* status,
                   int status_len, const char* form, int form_len, const char* access,
                   int access_len, const char* action, int action_len, const char* position,
                   int position_len, int recl, int handled, int* iostat, char* iomsg);
void io_probe_close(int unit, const char* status, int status_len, int handled, int* iostat,
                    char* iomsg);
void io_probe_position(int statement, int unit, int handled, int* iostat, char* iomsg);
void io_probe_inquire(int unit, const char* file, int file_len, int* exist, int* opened,
                      int* number, char* name);
}

namespace barracuda::differential::io {

namespace {

// The length of io_probe.f90.in's IOMSG and NAME buffers.
constexpr std::size_t kMessage = 1024;

int length(std::string_view text) {
    return static_cast<int>(text.size());
}

// A CHARACTER buffer of gfortran's, without the blanks that pad it.
std::string trimmed(const std::array<char, kMessage>& buffer) {
    const std::string_view text(buffer.data(), buffer.size());
    const std::size_t end = text.find_last_not_of(' ');
    return std::string(text.substr(0, end == std::string_view::npos ? 0 : end + 1));
}

fortran::Handles handles(bool handled) {
    return handled ? fortran::kIostat : fortran::Handles{};
}

// An item list as io_probe.f90.in takes it. Each array has an element even
// for no items, so that none is passed as a null pointer.
struct Packed {
    std::vector<int> types{0};
    std::vector<int> ints{0};
    std::vector<int> first{0};
    std::vector<int> last{0};
    std::vector<float> reals{0.0F};
    std::vector<double> doubles{0.0};
    std::string text;
    int n = 0;

    explicit Packed(const std::vector<Item>& items) : n(static_cast<int>(items.size())) {
        if (n > 0) {
            types.clear();
            ints.clear();
            first.clear();
            last.clear();
            reals.clear();
            doubles.clear();
        }
        for (const Item& item : items) {
            types.push_back(static_cast<int>(item.type));
            ints.push_back(item.integer);
            reals.push_back(item.real);
            doubles.push_back(item.real8);
            first.push_back(length(text) + 1);
            if (item.type == Type::kCharacter) {
                text += item.text;
            }
            last.push_back(length(text));
        }
    }

    // The items after a READ into these arrays.
    void unpack(std::vector<Item>& items) const {
        for (std::size_t j = 0; j < items.size(); ++j) {
            Item& item = items[j];
            item.integer = ints[j];
            item.real = reals[j];
            item.real8 = doubles[j];
            if (item.type == Type::kCharacter) {
                const auto begin = static_cast<std::size_t>(first[j] - 1);
                item.text = text.substr(begin, item.text.size());
            }
        }
    }
};

void put(fortran::Transfer& transfer, const std::vector<Item>& items) {
    for (const Item& item : items) {
        switch (item.type) {
            case Type::kCharacter:
                transfer << std::string_view(item.text);
                break;
            case Type::kInteger:
                transfer << item.integer;
                break;
            case Type::kReal:
                transfer << item.real;
                break;
            case Type::kDouble:
                transfer << item.real8;
                break;
            case Type::kLogical:
                transfer << (item.integer != 0);
                break;
        }
    }
}

void get(fortran::Transfer& transfer, std::vector<Item>& items) {
    for (Item& item : items) {
        switch (item.type) {
            case Type::kCharacter:
                transfer >> std::span<char>(item.text);
                break;
            case Type::kInteger:
                transfer >> item.integer;
                break;
            case Type::kReal:
                transfer >> item.real;
                break;
            case Type::kDouble:
                transfer >> item.real8;
                break;
            case Type::kLogical: {
                bool value = item.integer != 0;
                transfer >> value;
                item.integer = value ? 1 : 0;
                break;
            }
        }
    }
}

Result finish(fortran::Transfer& transfer) {
    Result result;
    result.iostat = transfer.finish();
    result.iomsg = transfer.iomsg();
    return result;
}

// Bytes as a C++ string literal would show them.
std::string visible(std::string_view text) {
    std::string out = "\"";
    for (const char c : text) {
        if (c == '\n') {
            out += "\\n";
        } else if (c == '"' || c == '\\') {
            out += '\\';
            out += c;
        } else if (c >= ' ' && c <= '~') {
            out += c;
        } else {
            std::array<char, 8> code{};
            (void)std::snprintf(code.data(), code.size(), "\\x%02x", static_cast<unsigned char>(c));
            out += code.data();
        }
    }
    return out + "\"";
}

bool same(const Item& a, const Item& b) {
    return a.type == b.type && a.text == b.text && a.integer == b.integer &&
           std::bit_cast<std::uint32_t>(a.real) == std::bit_cast<std::uint32_t>(b.real) &&
           std::bit_cast<std::uint64_t>(a.real8) == std::bit_cast<std::uint64_t>(b.real8);
}

Result position(int statement, int unit, bool handled) {
    Result result;
    std::array<char, kMessage> iomsg{};
    io_probe_position(statement, unit, handled ? 1 : 0, &result.iostat, iomsg.data());
    result.iomsg = trimmed(iomsg);
    return result;
}

// Each address goes to Fortran with its length, as a CHARACTER argument's
// hidden length.
// NOLINTBEGIN(bugprone-suspicious-stringview-data-usage)
fortran::Inquiry inquire(int unit, std::string_view file) {
    int exist = 0;
    int opened = 0;
    fortran::Inquiry inquiry;
    std::array<char, kMessage> name{};
    name.fill(' ');
    io_probe_inquire(unit, file.data(), length(file), &exist, &opened, &inquiry.number,
                     name.data());
    inquiry.exist = exist != 0;
    inquiry.opened = opened != 0;
    inquiry.name = trimmed(name);
    return inquiry;
}

}  // namespace

Item character(std::string_view text) {
    Item item;
    item.type = Type::kCharacter;
    item.text = text;
    return item;
}
Item integer(std::int32_t value) {
    Item item;
    item.integer = value;
    return item;
}
Item real(float value) {
    Item item;
    item.type = Type::kReal;
    item.real = value;
    return item;
}
Item real8(double value) {
    Item item;
    item.type = Type::kDouble;
    item.real8 = value;
    return item;
}
Item logical(bool value) {
    Item item;
    item.type = Type::kLogical;
    item.integer = value ? 1 : 0;
    return item;
}

std::string describe(const Item& item) {
    std::ostringstream out;
    out << std::hexfloat;
    switch (item.type) {
        case Type::kCharacter:
            out << visible(item.text);
            break;
        case Type::kInteger:
            out << item.integer;
            break;
        case Type::kReal:
            out << item.real << "F";
            break;
        case Type::kDouble:
            out << item.real8;
            break;
        case Type::kLogical:
            out << (item.integer != 0 ? ".TRUE." : ".FALSE.");
            break;
    }
    return out.str();
}

std::string describe(const std::vector<Item>& items) {
    std::string out;
    for (const Item& item : items) {
        out += out.empty() ? "" : ", ";
        out += describe(item);
    }
    return out;
}

std::string difference(const Result& port, const Result& reference) {
    std::string out;
    if (port.record != reference.record) {
        out += "\n  record: port " + visible(port.record) + "\n     gfortran " +
               visible(reference.record);
    }
    if (port.iostat != reference.iostat) {
        out += "\n  iostat: port " + std::to_string(port.iostat) + ", gfortran " +
               std::to_string(reference.iostat);
    }
    if (port.iomsg != reference.iomsg) {
        out +=
            "\n  iomsg: port " + visible(port.iomsg) + "\n    gfortran " + visible(reference.iomsg);
    }
    bool items_differ = port.items.size() != reference.items.size();
    for (std::size_t j = 0; !items_differ && j < port.items.size(); ++j) {
        items_differ = !same(port.items[j], reference.items[j]);
    }
    if (items_differ) {
        out += "\n  items: port " + describe(port.items) + "\n     gfortran " +
               describe(reference.items);
    }
    return out;
}

Result reference_write_internal(std::string_view format, const std::vector<Item>& items,
                                std::string record, bool handled) {
    const Packed packed(items);
    Result result;
    std::array<char, kMessage> iomsg{};
    io_probe_write_internal(format.data(), length(format), packed.n, packed.types.data(),
                            packed.ints.data(), packed.reals.data(), packed.doubles.data(),
                            packed.text.data(), length(packed.text), packed.first.data(),
                            packed.last.data(), handled ? 1 : 0, record.data(), length(record),
                            &result.iostat, iomsg.data());
    result.record = std::move(record);
    result.iomsg = trimmed(iomsg);
    return result;
}

Result port_write_internal(std::string_view format, const std::vector<Item>& items,
                           std::string record, bool handled) {
    auto transfer = fortran::write_internal(record, format, handles(handled));
    put(transfer, items);
    Result result = finish(transfer);
    result.record = std::move(record);
    return result;
}

Result reference_read_internal(std::string_view format, std::vector<Item> items,
                               std::string_view record, bool handled) {
    Packed packed(items);
    Result result;
    std::array<char, kMessage> iomsg{};
    io_probe_read_internal(format.data(), length(format), packed.n, packed.types.data(),
                           packed.ints.data(), packed.reals.data(), packed.doubles.data(),
                           packed.text.data(), length(packed.text), packed.first.data(),
                           packed.last.data(), handled ? 1 : 0, record.data(), length(record),
                           &result.iostat, iomsg.data());
    result.iomsg = trimmed(iomsg);
    packed.unpack(items);
    result.items = std::move(items);
    return result;
}

Result port_read_internal(std::string_view format, std::vector<Item> items, std::string_view record,
                          bool handled) {
    auto transfer = fortran::read_internal(record, format, handles(handled));
    get(transfer, items);
    Result result = finish(transfer);
    result.items = std::move(items);
    return result;
}

Result reference_write(int unit, std::string_view format, const std::vector<Item>& items, int rec,
                       bool handled) {
    const Packed packed(items);
    Result result;
    std::array<char, kMessage> iomsg{};
    io_probe_write_unit(unit, rec, format.data(), length(format), packed.n, packed.types.data(),
                        packed.ints.data(), packed.reals.data(), packed.doubles.data(),
                        packed.text.data(), length(packed.text), packed.first.data(),
                        packed.last.data(), handled ? 1 : 0, &result.iostat, iomsg.data());
    result.iomsg = trimmed(iomsg);
    return result;
}

Result port_write(fortran::Io& io, int unit, std::string_view format,
                  const std::vector<Item>& items, int rec, bool handled) {
    auto transfer = format.empty() ? io.write_unformatted(unit, handles(handled), rec)
                                   : io.write(unit, format, handles(handled), rec);
    put(transfer, items);
    return finish(transfer);
}

Result reference_read(int unit, std::string_view format, std::vector<Item> items, int rec,
                      bool handled) {
    Packed packed(items);
    Result result;
    std::array<char, kMessage> iomsg{};
    io_probe_read_unit(unit, rec, format.data(), length(format), packed.n, packed.types.data(),
                       packed.ints.data(), packed.reals.data(), packed.doubles.data(),
                       packed.text.data(), length(packed.text), packed.first.data(),
                       packed.last.data(), handled ? 1 : 0, &result.iostat, iomsg.data());
    result.iomsg = trimmed(iomsg);
    packed.unpack(items);
    result.items = std::move(items);
    return result;
}

Result port_read(fortran::Io& io, int unit, std::string_view format, std::vector<Item> items,
                 int rec, bool handled) {
    auto transfer = format.empty() ? io.read_unformatted(unit, handles(handled), rec)
                                   : io.read(unit, format, handles(handled), rec);
    get(transfer, items);
    Result result = finish(transfer);
    result.items = std::move(items);
    return result;
}

Result reference_open(const fortran::OpenSpec& spec) {
    const std::array<std::string_view, 6> specifiers = {spec.file,   spec.status, spec.form,
                                                        spec.access, spec.action, spec.position};
    int mask = 0;
    for (std::size_t i = 0; i < specifiers.size(); ++i) {
        if (!specifiers[i].empty()) {
            mask |= 1 << i;
        }
    }
    if (spec.recl != 0) {
        mask |= 1 << specifiers.size();
    }
    const bool handled = spec.handles.end || spec.handles.eor || spec.handles.error;
    Result result;
    std::array<char, kMessage> iomsg{};
    io_probe_open(spec.unit, mask, spec.file.data(), length(spec.file), spec.status.data(),
                  length(spec.status), spec.form.data(), length(spec.form), spec.access.data(),
                  length(spec.access), spec.action.data(), length(spec.action),
                  spec.position.data(), length(spec.position), spec.recl, handled ? 1 : 0,
                  &result.iostat, iomsg.data());
    result.iomsg = trimmed(iomsg);
    return result;
}

Result reference_close(int unit, std::string_view status, bool handled) {
    Result result;
    std::array<char, kMessage> iomsg{};
    io_probe_close(unit, status.data(), length(status), handled ? 1 : 0, &result.iostat,
                   iomsg.data());
    result.iomsg = trimmed(iomsg);
    return result;
}
// NOLINTEND(bugprone-suspicious-stringview-data-usage)

Result reference_rewind(int unit, bool handled) {
    return position(1, unit, handled);
}
Result reference_backspace(int unit, bool handled) {
    return position(2, unit, handled);
}
Result reference_flush(int unit, bool handled) {
    return position(3, unit, handled);
}

fortran::Inquiry reference_inquire_unit(int unit) {
    return inquire(unit, {});
}
fortran::Inquiry reference_inquire_file(std::string_view file) {
    return inquire(0, file);
}

Exit run_child(const std::function<void()>& body) {
    std::array<int, 2> out{};
    std::array<int, 2> err{};
    if (::pipe(out.data()) != 0 || ::pipe(err.data()) != 0) {
        return {};
    }
    // Whatever the parent buffered must not be written twice, including what
    // an earlier test's reference wrote to the screen.
    (void)std::fflush(nullptr);
    (void)reference_flush(6);
    const pid_t pid = ::fork();
    if (pid == 0) {
        ::dup2(out[1], STDOUT_FILENO);
        ::dup2(err[1], STDERR_FILENO);
        for (const int fd : {out[0], out[1], err[0], err[1]}) {
            ::close(fd);
        }
        body();
        std::exit(0);
    }
    ::close(out[1]);
    ::close(err[1]);
    Exit exit;
    std::array<pollfd, 2> fds = {pollfd{.fd = out[0], .events = POLLIN, .revents = 0},
                                 pollfd{.fd = err[0], .events = POLLIN, .revents = 0}};
    std::array<std::string*, 2> sinks = {&exit.out, &exit.err};
    int open = 2;
    while (open > 0 && ::poll(fds.data(), fds.size(), -1) > 0) {
        for (std::size_t i = 0; i < fds.size(); ++i) {
            if (fds[i].fd < 0 || fds[i].revents == 0) {
                continue;
            }
            std::array<char, 4096> chunk{};
            const ssize_t n = ::read(fds[i].fd, chunk.data(), chunk.size());
            if (n > 0) {
                sinks[i]->append(chunk.data(), static_cast<std::size_t>(n));
            } else {
                ::close(fds[i].fd);
                fds[i].fd = -1;
                --open;
            }
        }
    }
    int status = 0;
    if (pid > 0 && ::waitpid(pid, &status, 0) == pid && WIFEXITED(status)) {
        exit.status = WEXITSTATUS(status);
    }
    return exit;
}

std::string runtime_error_message(std::string_view err) {
    const std::size_t begin = err.find("Fortran runtime error: ");
    if (begin == std::string_view::npos) {
        return std::string(err);
    }
    std::size_t end = err.find("\n\nError termination", begin);
    end = end == std::string_view::npos ? err.size() : end + 1;
    return std::string(err.substr(begin, end - begin));
}

std::string file_bytes(const std::string& path) {
    std::ifstream file(path, std::ios::binary);
    if (!file) {
        return "<missing>";
    }
    return {std::istreambuf_iterator<char>(file), std::istreambuf_iterator<char>()};
}

}  // namespace barracuda::differential::io
