#include "fortran/io_error.hpp"

#include <unistd.h>

#include <algorithm>
#include <array>
#include <cerrno>
#include <cstdlib>
#include <cstring>
#include <string>
#include <string_view>

#include "fortran/unit.hpp"

namespace barracuda::fortran::detail {

void write_stderr(std::string_view text) {
    while (!text.empty()) {
        const ssize_t written = ::write(STDERR_FILENO, text.data(), text.size());
        if (written < 0) {
            if (errno == EINTR) {
                continue;
            }
            return;
        }
        text.remove_prefix(static_cast<std::size_t>(written));
    }
}

namespace {

struct DefaultMessage {
    IoError family;
    std::string_view text;
};

// translate_error's messages.
constexpr std::array kDefaultMessages = {
    DefaultMessage{IoError::kEor, "End of record"},
    DefaultMessage{IoError::kEnd, "End of file"},
    DefaultMessage{IoError::kOk, "Successful return"},
    DefaultMessage{IoError::kOs, "Operating system error"},
    DefaultMessage{IoError::kBadOption, "Bad statement option"},
    DefaultMessage{IoError::kMissingOption, "Missing statement option"},
    DefaultMessage{IoError::kOptionConflict, "Conflicting statement options"},
    DefaultMessage{IoError::kAlreadyOpen, "File already opened in another unit"},
    DefaultMessage{IoError::kBadUnit, "Unattached unit"},
    DefaultMessage{IoError::kFormat, "FORMAT error"},
    DefaultMessage{IoError::kBadAction, "Incorrect ACTION specified"},
    DefaultMessage{IoError::kEndfile, "Read past ENDFILE record"},
    DefaultMessage{IoError::kBadUs, "Corrupt unformatted sequential file"},
    DefaultMessage{IoError::kReadValue, "Bad value during read"},
    DefaultMessage{IoError::kReadOverflow, "Numeric overflow on read"},
    DefaultMessage{IoError::kInternal, "Internal error in run-time library"},
    DefaultMessage{IoError::kInternalUnit, "Internal unit I/O error"},
    DefaultMessage{IoError::kDirectEor, "Write exceeds length of DIRECT access record"},
    DefaultMessage{IoError::kShortRecord, "I/O past end of record on unformatted file"},
    DefaultMessage{IoError::kCorruptFile, "Unformatted file structure has been corrupted"},
    DefaultMessage{IoError::kInquireInternalUnit, "Inquire statement identifies an internal file"},
    DefaultMessage{IoError::kBadWaitId, "Bad ID in WAIT statement"},
};

}  // namespace

std::string_view default_message(int family) {
    const auto* found = std::ranges::find(kDefaultMessages, family, [](const DefaultMessage& m) {
        return static_cast<int>(m.family);
    });
    return found != kDefaultMessages.end() ? found->text : "Unknown error code";
}

std::string os_message(int error) {
    return std::strerror(error);  // NOLINT(concurrency-mt-unsafe)
}

void IoStatus::raise(int family, std::string_view message) {
    if (outcome_ == Outcome::kError) {
        return;
    }
    const int os_error = errno;
    const bool os = family == static_cast<int>(IoError::kOs);
    iostat_ = os ? os_error : family;
    if (!message.empty()) {
        message_ = message;
    } else if (os) {
        message_ = os_message(os_error);
    } else {
        message_ = default_message(family);
    }
    bool handled = false;
    if (family == static_cast<int>(IoError::kEor)) {
        outcome_ = Outcome::kEor;
        handled = handles_.eor;
    } else if (family == static_cast<int>(IoError::kEnd)) {
        outcome_ = Outcome::kEnd;
        handled = handles_.end;
    } else {
        outcome_ = Outcome::kError;
        handled = handles_.error;
    }
    if (!handled) {
        runtime_error(owner_, message_);
    }
}

void runtime_error(UnitTable* owner, std::string_view message) {
    std::string text = "Fortran runtime error: ";
    text += message;
    text += '\n';
    write_stderr(text);
    if (owner != nullptr) {
        owner->close_all();
    }
    std::exit(2);  // NOLINT(concurrency-mt-unsafe)
}

}  // namespace barracuda::fortran::detail
