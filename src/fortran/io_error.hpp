#pragma once

// The error model of one I/O statement, after libgfortran's generate_error:
// the IOSTAT codes and their default messages, and the choice between
// returning a condition to the statement and ending the program.

#include <string>
#include <string_view>

#include "fortran/io.hpp"

namespace barracuda::fortran::detail {

class UnitTable;

// libgfortran's LIBERROR_* families. Each value is the IOSTAT code, except
// that kOs reports errno.
enum class IoError : int {
    kEor = -2,
    kEnd = -1,
    kOk = 0,
    kOs = 5000,
    kOptionConflict,
    kBadOption,
    kMissingOption,
    kAlreadyOpen,
    kBadUnit,
    kFormat,
    kBadAction,
    kEndfile,
    kBadUs,
    kReadValue,
    kReadOverflow,
    kInternal,
    kInternalUnit,
    kAllocation,
    kDirectEor,
    kShortRecord,
    kCorruptFile,
    kInquireInternalUnit,
    kBadWaitId,
    kNoMemory,
};

// The condition a statement has met, IOPARM_LIBRETURN_*.
enum class Outcome { kOk, kError, kEnd, kEor };

// translate_error: the message of a family when the caller gives none.
std::string_view default_message(int family);

class IoStatus {
public:
    // owner is the unit table whose files are flushed if the program ends,
    // or null for a statement on an internal file.
    IoStatus(Handles handles, UnitTable* owner) : handles_(handles), owner_(owner) {}

    // generate_error: records the condition, or ends the program with
    // gfortran's message and exit status 2 when the statement does not
    // handle it. A recorded error masks every later condition. family is an
    // IoError value, or its negation where libgfortran passes one.
    void raise(int family, std::string_view message = {});
    void raise(IoError family, std::string_view message = {}) {
        raise(static_cast<int>(family), message);
    }

    [[nodiscard]] bool ok() const { return outcome_ == Outcome::kOk; }
    [[nodiscard]] Outcome outcome() const { return outcome_; }
    [[nodiscard]] int iostat() const { return iostat_; }
    [[nodiscard]] const std::string& message() const { return message_; }
    [[nodiscard]] UnitTable* owner() const { return owner_; }

private:
    Handles handles_;
    UnitTable* owner_;
    Outcome outcome_ = Outcome::kOk;
    int iostat_ = 0;
    std::string message_;
};

// runtime_error: "Fortran runtime error: " and the message on standard
// error, then the owner's units are closed and the program exits with 2.
[[noreturn]] void runtime_error(UnitTable* owner, std::string_view message);

// strerror for the message of an operating system error.
std::string os_message(int error);

// estr_write: the text on standard error, unbuffered.
void write_stderr(std::string_view text);

}  // namespace barracuda::fortran::detail
