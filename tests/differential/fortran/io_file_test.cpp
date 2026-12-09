// BarraCUDA
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// SPDX-License-Identifier: GPL-3.0-or-later

// Files written through fortran::Io and through gfortran's runtime by the
// same statements, compared byte for byte. Each side works in its own
// directory under io_file_test/<test name>, in the working directory.

#include <gtest/gtest.h>

#include <array>
#include <bit>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <functional>
#include <initializer_list>
#include <optional>
#include <set>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "io_probe.hpp"

namespace barracuda::differential::io {
namespace {

namespace fs = std::filesystem;

const std::vector<Item> kItems = {character("SWAN"), integer(4151), real(-1.5F), real8(2.25),
                                  logical(true)};

// One statement of a script that both runtimes run.
struct Step {
    enum class Kind : std::uint8_t {
        kOpen,
        kWrite,
        kRead,
        kClose,
        kRewind,
        kBackspace,
        kFlush,
        kInquireUnit,
        kInquireFile
    };
    Kind kind = Kind::kWrite;
    int unit = 0;
    // OPEN's specifiers, and FILE= of INQUIRE.
    std::string file;
    std::string status;
    std::string form;
    std::string access;
    std::string action;
    std::string position;
    int recl = 0;
    // A data transfer, unformatted when the format is empty.
    std::string format;
    std::vector<Item> items;
    int rec = 0;
    bool handled = true;
};

// OPEN, with the specifiers that are not omitted.
class Open {
public:
    explicit Open(int unit, std::string file = {}) {
        step_.kind = Step::Kind::kOpen;
        step_.unit = unit;
        step_.file = std::move(file);
    }
    Open& status(std::string value) {
        step_.status = std::move(value);
        return *this;
    }
    Open& form(std::string value) {
        step_.form = std::move(value);
        return *this;
    }
    Open& access(std::string value) {
        step_.access = std::move(value);
        return *this;
    }
    Open& action(std::string value) {
        step_.action = std::move(value);
        return *this;
    }
    Open& position(std::string value) {
        step_.position = std::move(value);
        return *this;
    }
    Open& recl(int value) {
        step_.recl = value;
        return *this;
    }
    operator Step() const { return step_; }  // NOLINT(google-explicit-constructor)

private:
    Step step_;
};

Step statement(Step::Kind kind, int unit) {
    Step step;
    step.kind = kind;
    step.unit = unit;
    return step;
}

Step write_to(int unit, std::string format, std::vector<Item> items = kItems, int rec = 0) {
    Step step = statement(Step::Kind::kWrite, unit);
    step.format = std::move(format);
    step.items = std::move(items);
    step.rec = rec;
    return step;
}

Step read_from(int unit, std::string format, std::vector<Item> items, int rec = 0) {
    Step step = write_to(unit, std::move(format), std::move(items), rec);
    step.kind = Step::Kind::kRead;
    return step;
}

Step close_unit(int unit, std::string status = {}) {
    Step step = statement(Step::Kind::kClose, unit);
    step.status = std::move(status);
    return step;
}

Step inquire_file(std::string file) {
    Step step = statement(Step::Kind::kInquireFile, 0);
    step.file = std::move(file);
    return step;
}

fortran::OpenSpec spec(const Step& step) {
    fortran::OpenSpec spec;
    spec.unit = step.unit;
    spec.file = step.file;
    spec.status = step.status;
    spec.form = step.form;
    spec.access = step.access;
    spec.action = step.action;
    spec.position = step.position;
    spec.recl = step.recl;
    spec.handles = step.handled ? fortran::kIostat : fortran::Handles{};
    return spec;
}

std::string describe(const fortran::Inquiry& inquiry) {
    return "exist=" + std::to_string(static_cast<int>(inquiry.exist)) +
           " opened=" + std::to_string(static_cast<int>(inquiry.opened)) +
           " number=" + std::to_string(inquiry.number) + " name=" + inquiry.name;
}

Result inquiry_result(const fortran::Inquiry& inquiry) {
    Result result;
    result.record = describe(inquiry);
    return result;
}

// fortran::Io gives no IOMSG for the statements that are not data
// transfers, so only gfortran's IOSTAT counts.
Result without_iomsg(Result result) {
    result.iomsg.clear();
    return result;
}

Result run_reference(const Step& step) {
    switch (step.kind) {
        case Step::Kind::kOpen:
            return without_iomsg(reference_open(spec(step)));
        case Step::Kind::kWrite:
            return reference_write(step.unit, step.format, step.items, step.rec, step.handled);
        case Step::Kind::kRead:
            return reference_read(step.unit, step.format, step.items, step.rec, step.handled);
        case Step::Kind::kClose:
            return without_iomsg(reference_close(step.unit, step.status, step.handled));
        case Step::Kind::kRewind:
            return without_iomsg(reference_rewind(step.unit, step.handled));
        case Step::Kind::kBackspace:
            return without_iomsg(reference_backspace(step.unit, step.handled));
        case Step::Kind::kFlush:
            return without_iomsg(reference_flush(step.unit, step.handled));
        case Step::Kind::kInquireUnit:
            return inquiry_result(reference_inquire_unit(step.unit));
        case Step::Kind::kInquireFile:
            return inquiry_result(reference_inquire_file(step.file));
    }
    return {};
}

Result run_port(fortran::Io& io, const Step& step) {
    const fortran::Handles handles = step.handled ? fortran::kIostat : fortran::Handles{};
    Result result;
    switch (step.kind) {
        case Step::Kind::kOpen:
            result.iostat = io.open(spec(step));
            break;
        case Step::Kind::kWrite:
            return port_write(io, step.unit, step.format, step.items, step.rec, step.handled);
        case Step::Kind::kRead:
            return port_read(io, step.unit, step.format, step.items, step.rec, step.handled);
        case Step::Kind::kClose:
            result.iostat = io.close(step.unit, step.status, handles);
            break;
        case Step::Kind::kRewind:
            result.iostat = io.rewind(step.unit, handles);
            break;
        case Step::Kind::kBackspace:
            result.iostat = io.backspace(step.unit, handles);
            break;
        case Step::Kind::kFlush:
            result.iostat = io.flush(step.unit, handles);
            break;
        case Step::Kind::kInquireUnit:
            return inquiry_result(io.inquire_unit(step.unit));
        case Step::Kind::kInquireFile:
            return inquiry_result(io.inquire_file(step.file));
    }
    return result;
}

std::string describe(const Step& step) {
    switch (step.kind) {
        case Step::Kind::kOpen:
            return "OPEN (" + std::to_string(step.unit) + ", FILE='" + step.file + "', STATUS='" +
                   step.status + "', FORM='" + step.form + "', ACCESS='" + step.access +
                   "', ACTION='" + step.action + "', POSITION='" + step.position +
                   "', RECL=" + std::to_string(step.recl) + ")";
        case Step::Kind::kWrite:
        case Step::Kind::kRead:
            return std::string(step.kind == Step::Kind::kWrite ? "WRITE (" : "READ (") +
                   std::to_string(step.unit) + ", '" + step.format + "'" +
                   (step.rec != 0 ? ", REC=" + std::to_string(step.rec) : "") + ") " +
                   io::describe(step.items);
        case Step::Kind::kClose:
            return "CLOSE (" + std::to_string(step.unit) + ", STATUS='" + step.status + "')";
        case Step::Kind::kRewind:
            return "REWIND " + std::to_string(step.unit);
        case Step::Kind::kBackspace:
            return "BACKSPACE " + std::to_string(step.unit);
        case Step::Kind::kFlush:
            return "FLUSH " + std::to_string(step.unit);
        case Step::Kind::kInquireUnit:
            return "INQUIRE (UNIT=" + std::to_string(step.unit) + ")";
        case Step::Kind::kInquireFile:
            return "INQUIRE (FILE='" + step.file + "')";
    }
    return {};
}

// The external units a script connects, other than the preconnected ones.
std::set<int> units_of(const std::vector<Step>& steps) {
    std::set<int> units;
    for (const Step& step : steps) {
        const bool connects = step.kind == Step::Kind::kOpen || step.kind == Step::Kind::kWrite ||
                              step.kind == Step::Kind::kRead;
        if (connects && step.unit > 0 && step.unit != 5 && step.unit != 6) {
            units.insert(step.unit);
        }
    }
    return units;
}

class IoFileDifferential : public ::testing::Test {
protected:
    void SetUp() override {
        start_ = fs::current_path();
        root_ = start_ / "io_file_test" /
                ::testing::UnitTest::GetInstance()->current_test_info()->name();
        fs::remove_all(root_);
        fs::create_directories(root_ / "gfortran");
        fs::create_directories(root_ / "port");
        // Scratch files go to $TMPDIR, here in the build tree.
        fs::create_directories(scratch());
        if (const char* tmpdir = std::getenv("TMPDIR")) {
            tmpdir_ = tmpdir;
        }
        ::setenv("TMPDIR", scratch().c_str(), 1);
    }
    void TearDown() override {
        fs::current_path(start_);
        if (tmpdir_) {
            ::setenv("TMPDIR", tmpdir_->c_str(), 1);
        } else {
            ::unsetenv("TMPDIR");
        }
    }

    [[nodiscard]] fs::path scratch() const { return root_ / "tmp"; }

    // A file with the same bytes in each side's directory.
    void provide(const std::string& name, std::string_view bytes) const {
        for (const bool port : {false, true}) {
            std::ofstream file(path(port, name), std::ios::binary);
            file << bytes;
        }
    }

    // The directory of each side.
    [[nodiscard]] fs::path dir(bool port) const { return root_ / (port ? "port" : "gfortran"); }
    [[nodiscard]] std::string path(bool port, const std::string& name) const {
        return (dir(port) / name).string();
    }

    // Runs gfortran's statements, then the port's, each in its own
    // directory, and expects the same results and the same named files.
    void expect_same(const std::function<std::vector<Result>()>& reference,
                     const std::function<std::vector<Result>(fortran::Io&)>& port,
                     const std::vector<std::string>& files) {
        fs::current_path(dir(false));
        const std::vector<Result> expected = reference();
        fs::current_path(dir(true));
        std::vector<Result> actual;
        {
            fortran::Io io;
            actual = port(io);
        }
        fs::current_path(start_);
        ASSERT_EQ(actual.size(), expected.size());
        for (std::size_t i = 0; i < actual.size(); ++i) {
            EXPECT_EQ(difference(actual[i], expected[i]), "")
                << "statement " << i + 1 << (i < names_.size() ? ": " + names_[i] : "");
        }
        for (const std::string& name : files) {
            EXPECT_EQ(file_bytes(path(true, name)), file_bytes(path(false, name))) << name;
        }
    }

    // Runs the script with each runtime, and expects the same results and
    // the same named files. gfortran's units outlive the test, so its side
    // ends by closing every unit the script connected.
    void expect_same_script(const std::vector<Step>& steps, const std::vector<std::string>& files) {
        names_.clear();
        for (const Step& step : steps) {
            names_.push_back(describe(step));
        }
        expect_same(
            [&] {
                std::vector<Result> results;
                results.reserve(steps.size());
                for (const Step& step : steps) {
                    results.push_back(run_reference(step));
                }
                for (const int unit : units_of(steps)) {
                    (void)reference_close(unit);
                }
                return results;
            },
            [&](fortran::Io& io) {
                std::vector<Result> results;
                results.reserve(steps.size());
                for (const Step& step : steps) {
                    results.push_back(run_port(io, step));
                }
                return results;
            },
            files);
        names_.clear();
    }

    fs::path start_;
    fs::path root_;
    std::optional<std::string> tmpdir_;
    std::vector<std::string> names_;
};

// What a sequence of formatted WRITE statements does to a unit, with the
// unit closed at the end.
struct Writes {
    int unit;
    std::vector<std::string> formats;

    [[nodiscard]] std::vector<Result> reference() const {
        std::vector<Result> results;
        results.reserve(formats.size());
        for (const std::string& format : formats) {
            results.push_back(reference_write(unit, format, kItems));
        }
        return results;
    }
    [[nodiscard]] std::vector<Result> port(fortran::Io& io) const {
        std::vector<Result> results;
        results.reserve(formats.size());
        for (const std::string& format : formats) {
            results.push_back(port_write(io, unit, format, kItems));
        }
        return results;
    }
};

TEST_F(IoFileDifferential, WriteToAnUnconnectedUnitCreatesFortN) {
    const Writes writes{.unit = 27,
                        .formats = {"(A, I6, F6.2, F6.2, L2)", "(A/I6//F6.2)", "(2(A, 1X))", "()",
                                    "('$', A, $)", "(A, I6, F6.2, F6.2, L2, 'tail')", "(I5)",
                                    "(A, I6, T2, 'x', TL1, 3X)", "(A, 10X)", "(A, I3)"}};
    expect_same(
        [&] {
            std::vector<Result> results = writes.reference();
            EXPECT_EQ(reference_close(writes.unit).iostat, 0);
            return results;
        },
        [&](fortran::Io& io) { return writes.port(io); }, {"fort.27"});
}

TEST_F(IoFileDifferential, PreconnectedUnitsWriteToStandardOutputAndError) {
    const Writes out{.unit = 6,
                     .formats = {"(A, I6, F6.2)", "(' ** ', A, ': ',A)", "(A/A)", "()", "*"}};
    const Writes err{.unit = 0, .formats = {"(A, I6, F6.2)", "('$', A, $)", "(A)", "*"}};
    const Exit reference = run_child([&] {
        (void)out.reference();
        (void)err.reference();
        (void)out.reference();
    });
    const Exit port = run_child([&] {
        fortran::Io io;
        (void)out.port(io);
        (void)err.port(io);
        (void)out.port(io);
    });
    EXPECT_EQ(port.status, reference.status);
    EXPECT_EQ(port.out, reference.out);
    EXPECT_EQ(port.err, reference.err);
}

TEST_F(IoFileDifferential, StandardInputCannotBeWritten) {
    expect_same(
        [] { return std::vector<Result>{reference_write(5, "(A)", kItems)}; },
        [](fortran::Io& io) { return std::vector<Result>{port_write(io, 5, "(A)", kItems)}; }, {});
}

TEST_F(IoFileDifferential, NegativeUnitsAreErrors) {
    expect_same(
        [] { return std::vector<Result>{reference_write(-3, "(A)", kItems)}; },
        [](fortran::Io& io) { return std::vector<Result>{port_write(io, -3, "(A)", kItems)}; }, {});
}

Step rewind_unit(int unit) {
    return statement(Step::Kind::kRewind, unit);
}

Step backspace_unit(int unit) {
    return statement(Step::Kind::kBackspace, unit);
}

Step flush_unit(int unit) {
    return statement(Step::Kind::kFlush, unit);
}

Step inquire_unit(int unit) {
    return statement(Step::Kind::kInquireUnit, unit);
}

Step unhandled(Step step) {
    step.handled = false;
    return step;
}

// A CHARACTER variable of length n for READ to fill.
Item text(std::size_t n) {
    return character(std::string(n, '?'));
}

TEST_F(IoFileDifferential, ReadRecordsUntilTheEndOfTheFile) {
    provide("in.txt", "short\nlonger than ten\n\nlast");
    const Step line = read_from(10, "(A)", {text(10)});
    expect_same_script({Open(10, "in.txt").status("OLD"),
                        line,
                        line,
                        line,
                        line,
                        line,
                        line,
                        backspace_unit(10),
                        line,
                        backspace_unit(10),
                        backspace_unit(10),
                        line,
                        rewind_unit(10),
                        read_from(10, "(A5,A5)", {text(5), text(5)}),
                        read_from(10, "(A3/A3)", {text(3), text(3)}),
                        read_from(10, "(A2)", {text(2), text(2)}),
                        backspace_unit(10),
                        line,
                        rewind_unit(10),
                        rewind_unit(10),
                        read_from(10, "(A20)", {text(20)}),
                        read_from(10, "(A,A)", {text(3), text(3)}),
                        read_from(10, "(2A4)", {text(4), text(4), text(4)}),
                        close_unit(10),
                        close_unit(10)},
                       {"in.txt"});
}

TEST_F(IoFileDifferential, ReadLineEndings) {
    provide("crlf.txt", "a\r\nbb\r\n\r\nccc\rdd\n1,2\r\n12345\r");
    const Step line = read_from(11, "(A)", {text(4)});
    expect_same_script({Open(11, "crlf.txt"), line, line, line, line,
                        read_from(11, "(2I3)", {integer(-7), integer(-7)}), line, line,
                        rewind_unit(11), read_from(11, "(A1,A1,A1)", {text(1), text(1), text(1)}),
                        read_from(11, "(I1,1X,I1)", {integer(-7), integer(-7)}), line, line},
                       {"crlf.txt"});
}

TEST_F(IoFileDifferential, ReadAnEmptyFile) {
    provide("empty.txt", "");
    const Step line = read_from(12, "(A)", {text(4)});
    expect_same_script({Open(12, "empty.txt").status("OLD"), line, line, rewind_unit(12), line,
                        backspace_unit(12), line, read_from(12, "(I5)", {integer(-7)}),
                        rewind_unit(12), read_from(12, "()", {}), line},
                       {"empty.txt"});
}

TEST_F(IoFileDifferential, ReadNumbersFromRecords) {
    provide("numbers.txt", "  12  3.5\n 1.5E2 7\n-3\n\n4 5 6\nabc\n");
    expect_same_script(
        {Open(13, "numbers.txt").status("OLD").action("READ"),
         read_from(13, "(I4,F6.1)", {integer(-7), real(-7.5F)}),
         read_from(13, "(F6.1,I2)", {real8(-7.5), integer(-7)}),
         read_from(13, "(I2/I2)", {integer(-7), integer(-7)}),
         read_from(13, "(3I2)", {integer(-7), integer(-7), integer(-7)}),
         read_from(13, "(I5)", {integer(-7)}), read_from(13, "(I5)", {integer(-7)}),
         rewind_unit(13), read_from(13, "(I4)", {integer(-7), integer(-7), integer(-7)}),
         read_from(13, "(F5.1,I2)", {real(-7.5F), integer(-7), real(-7.5F), integer(-7)}),
         read_from(13, "(BZ,I5)", {integer(-7)}), read_from(13, "(10I2)", {integer(-7)}),
         read_from(13, "(L5)", {logical(false)})},
        {"numbers.txt"});
}

// List-directed reads continue across records, and each READ statement
// skips the rest of its last record.
TEST_F(IoFileDifferential, ListReadAcrossRecords) {
    provide("list.txt", "1 2\n3\n\n  4,5,\n6/ 7 8\n'a b' T 1.5\n2*\nx\n9 10\n");
    const std::vector<Item> three = {integer(-7), integer(-7), integer(-7)};
    expect_same_script({Open(20, "list.txt").status("OLD"),
                        read_from(20, "*", three),
                        read_from(20, "*", {integer(-7), integer(-7)}),
                        read_from(20, "*", three),
                        read_from(20, "*", {text(5), logical(false), real(-7.5F)}),
                        read_from(20, "*", three),
                        read_from(20, "*", {integer(-7)}),
                        read_from(20, "*", three),
                        read_from(20, "*", {integer(-7)}),
                        read_from(20, "*", {integer(-7)}),
                        backspace_unit(20),
                        read_from(20, "*", {integer(-7)}),
                        rewind_unit(20),
                        read_from(20, "*", {}),
                        read_from(20, "(A)", {text(10)}),
                        read_from(20, "*", {integer(-7)}),
                        read_from(20, "*", {real8(-7.5), text(3)}),
                        backspace_unit(20),
                        backspace_unit(20),
                        read_from(20, "(A)", {text(10)}),
                        read_from(20, "*", {text(3), text(3)}),
                        close_unit(20)},
                       {"list.txt"});
}

TEST_F(IoFileDifferential, ListReadLineEndings) {
    provide("crlf.txt", "1\r\n2\r\n\r\n'a\r\nb' c\r\n3\r\nT\r\n4");
    expect_same_script(
        {Open(21, "crlf.txt").status("OLD"), read_from(21, "*", {integer(-7), integer(-7)}),
         read_from(21, "*", {text(4), text(4)}), read_from(21, "*", {integer(-7)}),
         read_from(21, "*", {logical(false), integer(-7)}), read_from(21, "*", {integer(-7)}),
         rewind_unit(21), read_from(21, "*", {integer(-7), integer(-7), integer(-7), integer(-7)}),
         close_unit(21)},
        {"crlf.txt"});
}

TEST_F(IoFileDifferential, ListReadEndOfFile) {
    provide("end.txt", "1 2\n3");
    provide("tx.txt", "tx");
    provide("repeat.txt", "2*");
    provide("nan.txt", "nan(\n1\n");
    provide("blank.txt", "\n\n  \n");
    const std::vector<Item> two = {integer(-7), integer(-7)};
    expect_same_script({Open(22, "end.txt").status("OLD"),
                        read_from(22, "*", {integer(-7), integer(-7), integer(-7), integer(-7)}),
                        read_from(22, "*", two),
                        rewind_unit(22),
                        read_from(22, "*", two),
                        read_from(22, "*", two),
                        read_from(22, "*", two),
                        backspace_unit(22),
                        read_from(22, "*", two),
                        close_unit(22),
                        Open(23, "tx.txt").status("OLD"),
                        read_from(23, "*", {logical(false), logical(false)}),
                        close_unit(23),
                        Open(24, "repeat.txt").status("OLD"),
                        read_from(24, "*", two),
                        rewind_unit(24),
                        read_from(24, "*", {logical(false), logical(false)}),
                        rewind_unit(24),
                        read_from(24, "*", {text(2), text(2)}),
                        rewind_unit(24),
                        read_from(24, "*", {real(-7.5F), real(-7.5F), real(-7.5F)}),
                        close_unit(24),
                        Open(25, "nan.txt").status("OLD"),
                        read_from(25, "*", {real(-7.5F)}),
                        read_from(25, "*", {real(-7.5F)}),
                        read_from(25, "*", {real(-7.5F)}),
                        close_unit(25),
                        Open(26, "blank.txt").status("OLD"),
                        read_from(26, "*", {integer(-7)}),
                        rewind_unit(26),
                        read_from(26, "*", {}),
                        read_from(26, "*", {}),
                        read_from(26, "*", {}),
                        read_from(26, "*", {}),
                        close_unit(26)},
                       {"end.txt", "tx.txt", "repeat.txt", "nan.txt", "blank.txt"});
}

// In a file, 0xFF is a character like any other.
TEST_F(IoFileDifferential, ListReadBytesAboveAscii) {
    provide("bytes.txt", "a\xff b\n'\xe9\xff'\ntx\xe9(1) z\n\xff\n");
    expect_same_script(
        {Open(28, "bytes.txt").status("OLD"), read_from(28, "*", {text(3), text(3)}),
         read_from(28, "*", {text(3)}), read_from(28, "*", {logical(false), text(3)}),
         read_from(28, "*", {integer(-7)}), close_unit(28)},
        {"bytes.txt"});
}

// A WRITE after a list-directed READ replaces the records after the one
// the READ ended in.
TEST_F(IoFileDifferential, ListReadThenWrite) {
    provide("rw.txt", "1\n2 3\n4\n5\n");
    expect_same_script(
        {Open(27, "rw.txt").status("OLD"), read_from(27, "*", {integer(-7)}),
         read_from(27, "*", {integer(-7)}), write_to(27, "('new')", {}), rewind_unit(27),
         read_from(27, "*", {integer(-7), integer(-7), text(3), integer(-7)}), close_unit(27)},
        {"rw.txt"});
}

TEST_F(IoFileDifferential, WriteThenReadBack) {
    const Step line = read_from(14, "(A)", {text(12)});
    expect_same_script({Open(14, "data.txt").status("REPLACE"),
                        write_to(14, "(A, I6)"),
                        write_to(14, "(F8.3)", {real(1.25F), real(2.5F)}),
                        rewind_unit(14),
                        line,
                        write_to(14, "('replaced')", {}),
                        backspace_unit(14),
                        line,
                        line,
                        rewind_unit(14),
                        line,
                        line,
                        line,
                        backspace_unit(14),
                        backspace_unit(14),
                        write_to(14, "('second')", {}),
                        flush_unit(14),
                        backspace_unit(14),
                        backspace_unit(14),
                        backspace_unit(14),
                        line,
                        close_unit(14)},
                       {"data.txt"});
}

TEST_F(IoFileDifferential, AppendToAFile) {
    provide("log.txt", "old\n");
    provide("partial.txt", "no newline");
    expect_same_script(
        {Open(15, "log.txt").position("APPEND"), write_to(15, "('new')", {}), close_unit(15),
         Open(15, "log.txt").status("OLD").position("REWIND"), read_from(15, "(A)", {text(5)}),
         Open(15, "log.txt").position("APPEND"), write_to(15, "('newer')", {}), backspace_unit(15),
         read_from(15, "(A)", {text(5)}), close_unit(15), Open(16, "partial.txt").access("APPEND"),
         write_to(16, "('more')", {}), Open(16, "partial.txt").position("ASIS"),
         write_to(16, "('most')", {}), close_unit(16),
         Open(17, "fresh.txt").position("APPEND").status("NEW"), write_to(17, "('a')", {})},
        {"log.txt", "partial.txt", "fresh.txt"});
}

// A file is never open on two units here: gfortran refuses that only when
// the main program is not compiled by gfortran 8 or later, as in this test
// program, and fortran::Io allows it as SWAN's gfortran executable does.
TEST_F(IoFileDifferential, OpenStatusesAndSpecifiers) {
    provide("old.txt", "old\n");
    provide("ro2.txt", "ro\n");
    expect_same_script(
        {Open(20, "missing.txt").status("OLD"),
         Open(21, "new.txt").status("NEW"),
         write_to(21, "('new')", {}),
         close_unit(21),
         Open(22, "new.txt").status("NEW"),
         Open(23, "new.txt").status("REPLACE"),
         close_unit(23),
         Open(24, "unknown.txt"),
         close_unit(24),
         Open(25, "unknown2.txt").status("UNKNOWN"),
         Open(26, "x.txt").status("SCRATCH"),
         Open(27, "x.txt").status("bogus"),
         Open(27, "x.txt").form("bogus"),
         Open(27, "x.txt").access("bogus"),
         Open(27, "x.txt").action("bogus"),
         Open(27, "x.txt").position("bogus"),
         Open(28, "d.txt").access("DIRECT"),
         Open(28, "d.txt").access("DIRECT").recl(-1),
         Open(28, "d.txt").access("DIRECT").position("APPEND").recl(10),
         Open(28, "x.txt").access("APPEND").position("REWIND"),
         Open(-4, "x.txt"),
         Open(29, "  blank.txt   "),
         write_to(29, "('blank')", {}),
         Open(30, "old.txt")
             .status("old")
             .form("formatted")
             .access("sequential ")
             .action("readwrite  ")
             .position("asis "),
         read_from(30, "(A)", {text(3)}),
         close_unit(30),
         Open(31),
         write_to(31, "('fort')", {}),
         Open(32, "nodir/x.txt"),
         Open(33, "ro2.txt").action("READ"),
         write_to(33, "('x')", {}),
         Open(34, "wo.txt").action("WRITE"),
         read_from(34, "(A)", {text(3)}),
         Open(35, "u.bin").form("UNFORMATTED"),
         write_to(35, "('x')", {}),
         read_from(35, "(A)", {text(3)}),
         Open(36, "ro.txt").action("READ").status("NEW"),
         Open(37, "old.txt").status("OLD   "),
         close_unit(37),
         Open(38, "old.txt").status("Old").form("FORMATTED ")},
        {"missing.txt", "new.txt", "unknown.txt", "unknown2.txt", "x.txt", "d.txt", "blank.txt",
         "  blank.txt", "old.txt", "fort.31", "wo.txt", "u.bin", "ro.txt"});
}

TEST_F(IoFileDifferential, ReopenAConnectedUnit) {
    const Step line = read_from(40, "(A)", {text(8)});
    expect_same_script({Open(40, "a.txt"),
                        write_to(40, "('first')", {}),
                        Open(40, "a.txt"),
                        write_to(40, "('second')", {}),
                        Open(40, "a.txt").status("OLD"),
                        Open(40, "a.txt").status("NEW"),
                        Open(40, "a.txt").status("SCRATCH"),
                        Open(40, "a.txt").status("UNKNOWN"),
                        Open(40, "a.txt").form("UNFORMATTED"),
                        Open(40, "a.txt").access("DIRECT").recl(4),
                        Open(40, "a.txt").recl(100),
                        Open(40, "a.txt").action("READ"),
                        Open(40, "a.txt").position("REWIND"),
                        line,
                        Open(40, "a.txt").position("APPEND"),
                        write_to(40, "('third')", {}),
                        Open(40, "./a.txt"),
                        write_to(40, "('fourth')", {}),
                        Open(40),
                        write_to(40, "('fifth')", {}),
                        Open(40, "b.txt"),
                        write_to(40, "('other')", {}),
                        Open(40, "a.txt").status("OLD").position("REWIND"),
                        line,
                        line,
                        close_unit(40),
                        close_unit(40)},
                       {"a.txt", "b.txt"});
}

// CLOSE of a negative unit that is not connected is left out: libgfortran
// 14 crashes there, and fortran::Io does nothing.
TEST_F(IoFileDifferential, CloseStatuses) {
    expect_same_script(
        {Open(41, "keep.txt"), write_to(41, "('keep')", {}), close_unit(41, "KEEP"),
         Open(42, "delete.txt"), write_to(42, "('delete')", {}), close_unit(42, "delete "),
         Open(43, "bogus.txt"), close_unit(43, "bogus"), inquire_unit(43), close_unit(43),
         close_unit(44), Open(45).status("SCRATCH"), close_unit(45, "KEEP"), inquire_unit(45),
         close_unit(45, "DELETE"), Open(46, "twice.txt"), close_unit(46, "DELETE"),
         close_unit(46, "DELETE")},
        {"keep.txt", "delete.txt", "bogus.txt", "twice.txt"});
    EXPECT_TRUE(fs::is_empty(scratch()));
}

TEST_F(IoFileDifferential, ScratchFiles) {
    const Step line = read_from(47, "(A)", {text(6)});
    expect_same_script(
        {Open(47).status("SCRATCH"), write_to(47, "('one'/'two')", {}), inquire_unit(47),
         rewind_unit(47), line, line, line, backspace_unit(47), line, close_unit(47),
         Open(48).status("SCRATCH").form("UNFORMATTED"), write_to(48, "(A)", {}), close_unit(48)},
        {});
    EXPECT_TRUE(fs::is_empty(scratch()));
}

TEST_F(IoFileDifferential, Inquire) {
    provide("in.txt", "in\n");
    expect_same_script({inquire_unit(50),
                        inquire_unit(-3),
                        inquire_unit(0),
                        inquire_unit(5),
                        inquire_unit(6),
                        inquire_file("in.txt"),
                        inquire_file("missing.txt"),
                        inquire_file("in.txt   "),
                        Open(50, "in.txt"),
                        inquire_unit(50),
                        inquire_file("in.txt"),
                        inquire_file("./in.txt"),
                        inquire_file("  in.txt"),
                        Open(51),
                        inquire_unit(51),
                        inquire_file("fort.51"),
                        Open(52).status("SCRATCH"),
                        inquire_unit(52),
                        write_to(53, "('x')", {}),
                        inquire_unit(53),
                        inquire_file("fort.53"),
                        close_unit(50),
                        inquire_unit(50),
                        inquire_file("in.txt")},
                       {"in.txt", "fort.51", "fort.53"});
}

// Negative units are left out: libgfortran 14 crashes on REWIND, BACKSPACE
// and FLUSH of a negative unit that is not connected.
TEST_F(IoFileDifferential, PositioningErrors) {
    expect_same_script(
        {rewind_unit(60), backspace_unit(61), flush_unit(62),
         Open(63, "d.txt").access("DIRECT").recl(8), rewind_unit(63), backspace_unit(63),
         flush_unit(63), Open(64, "s.txt").access("STREAM").form("UNFORMATTED"), backspace_unit(64),
         rewind_unit(64), Open(65, "f.txt"), backspace_unit(65), flush_unit(65), flush_unit(6),
         flush_unit(0)},
        {"d.txt", "s.txt", "f.txt"});
}

// Without IOSTAT= or ERR=, an error ends the program with libgfortran's
// message, after the files are flushed and closed.
TEST_F(IoFileDifferential, UnhandledErrorsEndTheProgram) {
    provide("bad.txt", "1 x\n");
    const std::vector<std::vector<Step>> scripts = {
        {write_to(70, "('flushed')", {}), unhandled(Open(71, "missing.txt").status("OLD"))},
        {write_to(70, "('flushed')", {}), unhandled(Open(71, "x.txt").status("bogus"))},
        {write_to(70, "('flushed')", {}), unhandled(close_unit(70, "bogus"))},
        {write_to(70, "('flushed')", {}), unhandled(read_from(70, "(A)", {text(3)}))},
        {Open(72, "d.txt").access("DIRECT").recl(4), unhandled(rewind_unit(72))},
        {unhandled(backspace_unit(73))},
        {unhandled(flush_unit(74))},
        {Open(75, "x.txt"), unhandled(Open(75, "x.txt").status("NEW"))},
        {Open(76, "e.txt"), unhandled(read_from(76, "(A)", {text(3)}))},
        {Open(77, "e.txt").action("READ"), unhandled(write_to(77, "('x')", {}))},
        {Open(78, "bad.txt").status("OLD"),
         unhandled(read_from(78, "*", {integer(-7), integer(-7)}))},
        {Open(79, "e.txt"), unhandled(read_from(79, "*", {integer(-7)}))},
        {Open(80, "u.bin").form("UNFORMATTED"), write_to(80, "", {integer(1)}), rewind_unit(80),
         unhandled(read_from(80, "", {integer(-7), integer(-7)}))},
        {Open(81, "u.bin").form("UNFORMATTED").status("OLD"), unhandled(read_from(81, "", {})),
         unhandled(read_from(81, "", {}))},
        {Open(82, "d.txt").form("UNFORMATTED").access("DIRECT").recl(4),
         unhandled(write_to(82, "", {real8(1.5)}, 1))}};
    for (std::size_t i = 0; i < scripts.size(); ++i) {
        const std::vector<Step>& steps = scripts[i];
        fs::current_path(dir(false));
        const Exit reference = run_child([&] {
            for (const Step& step : steps) {
                (void)run_reference(step);
            }
        });
        fs::current_path(dir(true));
        const Exit port = run_child([&] {
            fortran::Io io;
            for (const Step& step : steps) {
                (void)run_port(io, step);
            }
        });
        fs::current_path(start_);
        EXPECT_EQ(reference.status, 2) << "script " << i;
        EXPECT_FALSE(runtime_error_message(reference.err).empty()) << "script " << i;
        EXPECT_EQ(port.status, reference.status) << "script " << i;
        EXPECT_EQ(port.out, reference.out) << "script " << i;
        EXPECT_EQ(runtime_error_message(port.err), runtime_error_message(reference.err))
            << "script " << i;
        for (const std::string name : {"fort.70", "x.txt", "d.txt", "e.txt", "u.bin"}) {
            EXPECT_EQ(file_bytes(path(true, name)), file_bytes(path(false, name)))
                << "script " << i << ": " << name;
        }
    }
}

// Unformatted transfer: the bytes of the items as they are in memory.
Step write_unformatted(int unit, std::vector<Item> items, int rec = 0) {
    return write_to(unit, "", std::move(items), rec);
}

Step read_unformatted(int unit, std::vector<Item> items, int rec = 0) {
    return read_from(unit, "", std::move(items), rec);
}

// The bytes of native 4-byte integers, for record markers and data.
std::string int32_bytes(std::initializer_list<std::int32_t> values) {
    std::string bytes;
    for (const std::int32_t value : values) {
        const auto chunk = std::bit_cast<std::array<char, sizeof(value)>>(value);
        bytes.append(chunk.data(), chunk.size());
    }
    return bytes;
}

// A sequential record sits between two markers that hold its length.
TEST_F(IoFileDifferential, UnformattedSequentialRecords) {
    const std::vector<Item> targets = {text(4), integer(-7), real(-7.5F), real8(-7.5),
                                       logical(false)};
    const Step one = read_unformatted(83, {integer(-7)});
    expect_same_script({Open(83, "seq.bin").form("UNFORMATTED"),
                        write_unformatted(83, kItems),
                        write_unformatted(83, {}),
                        write_unformatted(83, {character(""), integer(1), integer(2)}),
                        write_unformatted(83, {real8(3.5), character("abc")}),
                        rewind_unit(83),
                        read_unformatted(83, targets),
                        read_unformatted(83, {}),
                        one,
                        read_unformatted(83, {real8(-7.5), text(3)}),
                        one,
                        one,
                        backspace_unit(83),
                        backspace_unit(83),
                        read_unformatted(83, {real8(-7.5)}),
                        backspace_unit(83),
                        backspace_unit(83),
                        write_unformatted(83, {real(0.5F)}),
                        backspace_unit(83),
                        read_unformatted(83, {real(-7.5F)}),
                        one,
                        rewind_unit(83),
                        read_unformatted(83, {text(24)}),
                        write_unformatted(83, {logical(true)}),
                        flush_unit(83),
                        rewind_unit(83),
                        read_unformatted(83, {}),
                        read_unformatted(83, {logical(false)}),
                        close_unit(83),
                        write_unformatted(84, {integer(84)}),
                        Open(85, "seq.bin").status("OLD"),
                        read_from(85, "(A)", {text(8)}),
                        close_unit(85)},
                       {"seq.bin", "fort.84"});
}

// A READ that wants more than its record holds fails, and the next READ
// starts at the next record.
TEST_F(IoFileDifferential, UnformattedReadPastTheEndOfARecord) {
    expect_same_script({Open(86, "short.bin").form("UNFORMATTED").status("REPLACE"),
                        write_unformatted(86, {integer(1)}),
                        write_unformatted(86, {}),
                        write_unformatted(86, {integer(2), integer(3)}),
                        write_unformatted(86, {character("abcdef")}),
                        rewind_unit(86),
                        read_unformatted(86, {integer(-7), integer(-7)}),
                        read_unformatted(86, {integer(-7)}),
                        read_unformatted(86, {integer(-7), integer(-7)}),
                        read_unformatted(86, {text(8)}),
                        read_unformatted(86, {}),
                        rewind_unit(86),
                        read_unformatted(86, {real8(-7.5)}),
                        read_unformatted(86, {text(0), integer(-7)}),
                        close_unit(86),
                        Open(87, "recl.bin").form("UNFORMATTED").status("REPLACE").recl(8),
                        write_unformatted(87, {integer(1), integer(2)}),
                        write_unformatted(87, {integer(1), integer(2), integer(3)}),
                        write_unformatted(87, {integer(4)}),
                        rewind_unit(87),
                        read_unformatted(87, {integer(-7), integer(-7), integer(-7)}),
                        read_unformatted(87, {integer(-7), integer(-7)}),
                        backspace_unit(87),
                        write_unformatted(87, {integer(5)}),
                        close_unit(87)},
                       {"short.bin", "recl.bin"});
}

// A record longer than a subrecord continues in the next one, which a
// negative marker announces. Writing one takes 2 GiB, so the files that
// have them are made here, along with damaged ones.
TEST_F(IoFileDifferential, UnformattedSubrecordsAndDamage) {
    provide("sub.bin", int32_bytes({-8, 1, 2, 8, 4, 3, -4, 4, 5, 4}));
    provide("corrupt.bin", int32_bytes({8, 1}));
    provide("marker.bin", int32_bytes({4, 1, 4}) + std::string("\x04\x00", 2));
    const std::vector<Item> three = {integer(-7), integer(-7), integer(-7)};
    expect_same_script({Open(88, "sub.bin").form("UNFORMATTED").status("OLD"),
                        read_unformatted(88, three),
                        read_unformatted(88, {integer(-7)}),
                        rewind_unit(88),
                        read_unformatted(88, {integer(-7)}),
                        read_unformatted(88, {integer(-7)}),
                        backspace_unit(88),
                        backspace_unit(88),
                        read_unformatted(88, {integer(-7), integer(-7), integer(-7), integer(-7)}),
                        read_unformatted(88, {}),
                        read_unformatted(88, {}),
                        rewind_unit(88),
                        read_unformatted(88, {text(12)}),
                        write_unformatted(88, {integer(6)}),
                        rewind_unit(88),
                        read_unformatted(88, {}),
                        read_unformatted(88, {integer(-7)}),
                        close_unit(88),
                        Open(89, "corrupt.bin").form("UNFORMATTED").status("OLD"),
                        read_unformatted(89, {integer(-7), integer(-7)}),
                        read_unformatted(89, {integer(-7)}),
                        close_unit(89),
                        Open(90, "marker.bin").form("UNFORMATTED").status("OLD"),
                        read_unformatted(90, {integer(-7)}),
                        read_unformatted(90, {integer(-7)}),
                        read_unformatted(90, {integer(-7)}),
                        close_unit(90)},
                       {"sub.bin", "corrupt.bin", "marker.bin"});
}

// Direct access records of RECL bytes, numbered from 1, end in zero bytes.
// As in libgfortran, a statement that fails in a record leaves the unit in
// that record, so the next one goes on with what was left of it, and a
// failed WRITE still forbids a READ.
TEST_F(IoFileDifferential, UnformattedDirectAccess) {
    provide("partial.bin", int32_bytes({1}) + std::string("\x02\x00", 2));
    const std::vector<Item> two = {integer(-7), integer(-7)};
    expect_same_script(
        {Open(91, "direct.bin").form("UNFORMATTED").access("DIRECT").recl(8).status("REPLACE"),
         write_unformatted(91, {integer(1)}, 3),
         write_unformatted(91, {integer(2), integer(3)}, 1),
         write_unformatted(91, {integer(4), integer(5), integer(6)}, 2),
         write_unformatted(91, {real8(1.5)}, 2),
         write_unformatted(91, {}, 5),
         write_unformatted(91, {real8(2.5)}, 2),
         write_unformatted(91, {character("abcdefghij")}, 4),
         write_unformatted(91, {character("abcdefgh")}, 4),
         read_unformatted(91, two, 3),
         read_unformatted(91, {integer(-7), integer(-7), integer(-7)}, 1),
         read_unformatted(91, {real8(-7.5)}, 2),
         read_unformatted(91, {}, 1),
         read_unformatted(91, {real8(-7.5)}, 2),
         read_unformatted(91, {text(8)}, 4),
         read_unformatted(91, two, 5),
         read_unformatted(91, {integer(-7)}, 6),
         read_unformatted(91, {integer(-7)}, -1),
         read_unformatted(91, {integer(-7)}),
         write_unformatted(91, {integer(7)}),
         write_unformatted(91, {integer(7)}, 2),
         read_unformatted(91, two, 2),
         write_unformatted(91, {integer(8), integer(9), integer(10)}, 2),
         read_unformatted(91, two, 2),
         write_unformatted(91, {}, 6),
         read_unformatted(91, two, 2),
         close_unit(91),
         Open(92, "matlab.bin").form("UNFORMATTED").access("DIRECT").recl(4).status("REPLACE"),
         write_unformatted(92, {integer(0)}, 1),
         write_unformatted(92, {real(1.5F)}, 2),
         write_unformatted(92, {character("name")}, 3),
         write_unformatted(92, {character("ab")}, 4),
         write_unformatted(92, {logical(true)}, 6),
         close_unit(92),
         Open(93, "partial.bin").form("UNFORMATTED").access("DIRECT").recl(4).status("OLD"),
         read_unformatted(93, {integer(-7)}, 2),
         read_unformatted(93, {integer(-7)}, 1),
         read_unformatted(93, {integer(-7)}, 3),
         close_unit(93)},
        {"direct.bin", "matlab.bin", "partial.bin"});
}

// Stream access has no records: each transfer goes on from the last.
TEST_F(IoFileDifferential, UnformattedStreamAccess) {
    expect_same_script(
        {Open(94, "stream.bin").form("UNFORMATTED").access("STREAM").status("REPLACE"),
         write_unformatted(94, kItems),
         write_unformatted(94, {character("tail")}),
         write_unformatted(94, {}),
         rewind_unit(94),
         read_unformatted(94, {text(4), integer(-7)}),
         read_unformatted(94, {real(-7.5F)}),
         read_unformatted(94, {text(20)}),
         read_unformatted(94, {integer(-7)}),
         write_unformatted(94, {integer(9)}),
         rewind_unit(94),
         read_unformatted(94, {text(32)}),
         write_unformatted(94, {integer(1)}, 1),
         write_unformatted(94, {integer(1)}, 2),
         read_unformatted(94, {integer(-7)}, 1),
         close_unit(94),
         Open(95, "vtk.bin").access("STREAM").status("REPLACE"),
         write_unformatted(95, {character("# vtk"), integer(3), real(0.25F), real8(-0.0)}),
         write_to(95, "(A)", {character("x")}),
         close_unit(95),
         Open(96, "text.txt"),
         write_unformatted(96, {integer(1)}),
         read_unformatted(96, {integer(-7)}),
         close_unit(96)},
        {"stream.bin", "vtk.bin", "text.txt"});
}

// List-directed WRITE: a record per statement however long it is, which
// the format buffer passes on before the statement ends, and an end of
// record condition past RECL=.
TEST_F(IoFileDifferential, ListWriteRecords) {
    constexpr int kMany = 50000;
    std::vector<Item> many;
    many.reserve(kMany);
    for (int i = 0; i < kMany; ++i) {
        many.push_back(integer(i * 7919));
    }
    const std::vector<Item> three = {integer(1), integer(2), integer(3)};
    expect_same_script(
        {Open(31, "list.txt").status("REPLACE"), write_to(31, "*"), write_to(31, "*", {}),
         write_to(31, "*", many), write_to(31, "*", {character("a"), character("b"), real8(-0.0)}),
         rewind_unit(31), read_from(31, "*", {text(4), integer(-7), real(-7.0F)}),
         write_to(31, "*", {real(0.1F)}), close_unit(31),
         Open(32, "recl.txt").status("REPLACE").recl(30),
         write_to(32, "*", {integer(1), integer(2)}), write_to(32, "*", three),
         write_to(32, "*", {integer(4)}), close_unit(32),
         Open(33, "recl2.txt").status("REPLACE").recl(20), write_to(33, "*", three),
         close_unit(33)},
        {"list.txt", "recl.txt", "recl2.txt"});
}

// Closing standard output makes unit 6 an ordinary unit, which a WRITE
// then connects to fort.6.
TEST_F(IoFileDifferential, ClosingStandardOutput) {
    const std::vector<Step> steps = {write_to(6, "('out')", {}),  close_unit(6), inquire_unit(6),
                                     write_to(6, "('file')", {}), close_unit(6), Open(6, "six.txt"),
                                     write_to(6, "('six')", {})};
    std::vector<Exit> exits;
    for (const bool port : {false, true}) {
        fs::current_path(dir(port));
        exits.push_back(run_child([&] {
            std::vector<Result> results;
            if (port) {
                fortran::Io io;
                for (const Step& step : steps) {
                    results.push_back(run_port(io, step));
                }
            } else {
                for (const Step& step : steps) {
                    results.push_back(run_reference(step));
                }
            }
            for (const Result& result : results) {
                (void)std::fprintf(stderr, "%d %s\n", result.iostat, result.record.c_str());
            }
        }));
        fs::current_path(start_);
    }
    EXPECT_EQ(exits[1].status, exits[0].status);
    EXPECT_EQ(exits[1].out, exits[0].out);
    EXPECT_EQ(exits[1].err, exits[0].err);
    for (const std::string name : {"fort.6", "six.txt"}) {
        EXPECT_EQ(file_bytes(path(true, name)), file_bytes(path(false, name))) << name;
    }
}

TEST_F(IoFileDifferential, ListReadSeparatorsAfterARecord) {
    const std::vector<std::string> contents = {
        "1\n,2\n", "1\n  ,  2\n", "1,\n,2\n", "1\n,\n2\n", "1\n,",  "1\n, \n", "1\n/\n2\n",
        "1\n,/\n", "-",           "+",        "'abc'",     "'ab''", "'ab",     "1.5e",
        "1.5e+",   "-.",          "2*-",      "2*..",      ";",     "1;2\n",   "1 ;\n",
        "1\r",     "1\r  \n2\n",  "1,;\n",    ".*.",       ".5*."};
    const std::vector<Item> integers = {integer(-7), integer(-7), integer(-7)};
    const std::vector<Item> reals = {real(-7.5F), real(-7.5F), real(-7.5F)};
    std::vector<Step> steps;
    std::vector<std::string> files;
    for (std::size_t i = 0; i < contents.size(); ++i) {
        const std::string name = "separators" + std::to_string(i) + ".txt";
        provide(name, contents[i]);
        files.push_back(name);
        steps.insert(steps.end(),
                     {Open(30, name).status("OLD"), read_from(30, "*", integers), rewind_unit(30),
                      read_from(30, "*", reals), rewind_unit(30),
                      read_from(30, "*", {text(4), text(4), text(4)}), close_unit(30)});
    }
    expect_same_script(steps, files);
}

TEST_F(IoFileDifferential, ReadPositioningPastTheEndOfARecord) {
    // The last record has no newline. A READ ending in $ stays in its
    // record, so the last two statements read "uv" and then the end.
    provide("short.txt", "ab\ncd\nef\ngh\nij\nkl\nmn\nop\nqr\nst\nuv");
    expect_same_script(
        {Open(31, "short.txt").status("OLD"), read_from(31, "($, A5)", {text(5)}),
         read_from(31, "(A1, $)", {text(1)}), read_from(31, "(A1, 5X, A1)", {text(1), text(1)}),
         read_from(31, "(A3, T1, A2)", {text(3), text(2)}),
         read_from(31, "(A5, TL2, A2)", {text(5), text(2)}), read_from(31, "(T4, A1)", {text(1)}),
         read_from(31, "(A1, $, A5)", {text(1), text(5)}), read_from(31, "(5X, A1)", {text(1)}),
         read_from(31, "(A5, 2X, A1)", {text(5), text(1)}),
         read_from(31, "($, A5, A5)", {text(5), text(5)}),
         read_from(31, "(A1, 5X, A1)", {text(1), text(1)}),
         read_from(31, "(A1, 5X, A1)", {text(1), text(1)}),
         read_from(31, "(A1, 5X, A1)", {text(1), text(1)}), close_unit(31)},
        {"short.txt"});
}

// In an external record a comma ends a numeric field early, but not an A
// field.
TEST_F(IoFileDifferential, CommasEndNumericFields) {
    provide("commas.txt", "1,2\n3.5,-4\n12,\n,7\nab,cd\n");
    const std::vector<Item> integers = {integer(-7), integer(-7)};
    expect_same_script({Open(32, "commas.txt").status("OLD"), read_from(32, "(I5, I5)", integers),
                        read_from(32, "(F5.1, F5.1)", {real(-7.5F), real(-7.5F)}),
                        read_from(32, "(I5, I5)", integers), read_from(32, "(I5, I5)", integers),
                        read_from(32, "(A4, A2)", {text(4), text(2)}), close_unit(32)},
                       {"commas.txt"});
}

// A list-directed record longer than the half megabyte libgfortran keeps
// buffered.
TEST_F(IoFileDifferential, ListReadOfAVeryLongRecord) {
    provide("long.txt", std::string(600000, ' ') + "1 2\n3\n");
    expect_same_script(
        {Open(33, "long.txt").status("OLD"),
         read_from(33, "*", {integer(-7), integer(-7), integer(-7)}), close_unit(33)},
        {"long.txt"});
}

TEST_F(IoFileDifferential, FormattedDirectAccess) {
    const std::vector<Item> two = {integer(-7), integer(-7)};
    expect_same_script(
        {Open(61, "direct.txt").form("FORMATTED").access("DIRECT").recl(10).status("REPLACE"),
         write_to(61, "(I5)", {integer(12)}, 2),
         write_to(61, "(A)", {character("abcdefghijkl")}, 1),
         write_to(61, "(A)", {character("abcdefghij")}, 1),
         write_to(61, "(I3/I3)", {integer(1), integer(2)}, 3),
         // List-directed transfers take no REC=, so they cannot reach a
         // direct-access record.
         write_to(61, "*", {integer(3)}), write_to(61, "(I5)", {integer(5)}),
         read_from(61, "(I5)", {integer(-7)}, 2), read_from(61, "(A12)", {text(12)}, 2),
         read_from(61, "(A)", {text(10)}, 1), read_from(61, "(I3/I3)", two, 3),
         read_from(61, "(I5)", {integer(-7)}, 9), read_from(61, "(I5)", {integer(-7)}, 6),
         read_from(61, "*", {integer(-7)}), read_from(61, "(I5)", {integer(-7)}),
         read_from(61, "(I5)", {integer(-7)}, -2),
         read_from(61, "(A10, A5)", {text(10), text(5)}, 1), close_unit(61),
         Open(62, "direct.txt").access("DIRECT").recl(10).status("OLD"), close_unit(62),
         Open(63, "append.txt").form("FORMATTED").access("DIRECT").recl(4).position("APPEND"),
         Open(64, "sequential.txt"), write_to(64, "(I3)", {integer(1)}, 2),
         read_from(64, "(I3)", {integer(-7)}, 1), close_unit(64)},
        {"direct.txt", "append.txt", "sequential.txt"});
}

TEST_F(IoFileDifferential, FormattedStreamAccess) {
    provide("crlf.txt", "ab\r\ncd\r\nlast");
    const Step line = read_from(66, "(A)", {text(8)});
    const Step crlf = read_from(67, "(A)", {text(8)});
    expect_same_script({Open(66, "stream.txt").access("STREAM").form("FORMATTED").status("REPLACE"),
                        write_to(66, "(A, I6)"),
                        write_to(66, "(F8.3/I3)", {real(1.25F), integer(4)}),
                        write_to(66, "*", {integer(3), real(2.5F)}),
                        write_to(66, "('$', A, $)", {character("no newline")}),
                        write_to(66, "(A)", {character("after")}),
                        rewind_unit(66),
                        line,
                        line,
                        line,
                        line,
                        line,
                        line,
                        line,
                        backspace_unit(66),
                        rewind_unit(66),
                        read_from(66, "*", {text(4), integer(-7)}),
                        read_from(66, "(A4, I3)", {text(4), integer(-7)}),
                        rewind_unit(66),
                        write_to(66, "('short')", {}),
                        flush_unit(66),
                        line,
                        line,
                        close_unit(66),
                        Open(67, "crlf.txt").access("STREAM").form("FORMATTED").status("OLD"),
                        crlf,
                        crlf,
                        crlf,
                        crlf,
                        close_unit(67)},
                       {"stream.txt", "crlf.txt"});
}

// Devices whose writes fail or vanish, and a file that only root could
// write, which an OPEN without ACTION= connects for reading.
TEST_F(IoFileDifferential, SpecialFiles) {
    expect_same_script({Open(71, "/dev/full"),
                        write_to(71, "(A)", {character("lost")}),
                        flush_unit(71),
                        write_to(71, "(A)", {character("lost")}),
                        close_unit(71),
                        Open(72, "/dev/full").form("UNFORMATTED"),
                        write_unformatted(72, {integer(1)}),
                        flush_unit(72),
                        close_unit(72),
                        Open(73, "/dev/null"),
                        read_from(73, "(A)", {text(4)}),
                        write_to(73, "(A)", {character("gone")}),
                        rewind_unit(73),
                        backspace_unit(73),
                        read_from(73, "*", {integer(-7)}),
                        close_unit(73),
                        Open(74, "/proc/sys/kernel/ostype").status("OLD"),
                        read_from(74, "(A)", {text(8)}),
                        write_to(74, "(A)", {character("no")}),
                        close_unit(74)},
                       {});
}

}  // namespace
}  // namespace barracuda::differential::io
