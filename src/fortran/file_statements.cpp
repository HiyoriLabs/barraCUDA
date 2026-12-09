#include "fortran/file_statements.hpp"

#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <cerrno>
#include <cstdint>
#include <cstdio>
#include <optional>
#include <string>

namespace barracuda::fortran::detail {

namespace {

template <typename E>
struct Option {
    std::string_view name;
    E value;
};

constexpr std::array kAccessOptions{
    Option<Access>{"sequential", Access::kSequential},
    Option<Access>{"direct", Access::kDirect},
    Option<Access>{"append", Access::kAppend},
    Option<Access>{"stream", Access::kStream},
};
constexpr std::array kActionOptions{
    Option<Action>{"read", Action::kRead},
    Option<Action>{"write", Action::kWrite},
    Option<Action>{"readwrite", Action::kReadWrite},
};
constexpr std::array kFormOptions{
    Option<Form>{"formatted", Form::kFormatted},
    Option<Form>{"unformatted", Form::kUnformatted},
};
constexpr std::array kPositionOptions{
    Option<Position>{"asis", Position::kAsis},
    Option<Position>{"rewind", Position::kRewind},
    Option<Position>{"append", Position::kAppend},
};
constexpr std::array kStatusOptions{
    Option<Status>{"unknown", Status::kUnknown}, Option<Status>{"old", Status::kOld},
    Option<Status>{"new", Status::kNew},         Option<Status>{"replace", Status::kReplace},
    Option<Status>{"scratch", Status::kScratch},
};

enum class CloseStatus : std::uint8_t { kDelete, kKeep, kUnspecified };
constexpr std::array kCloseStatusOptions{
    Option<CloseStatus>{"keep", CloseStatus::kKeep},
    Option<CloseStatus>{"delete", CloseStatus::kDelete},
};

// The record markers of unformatted sequential files.
constexpr Offset kRecordMarker = 4;
// formatted_backspace reads back this many bytes at a time.
constexpr Offset kReadChunk = 4096;

constexpr char ascii_lower(char c) {
    return c >= 'A' && c <= 'Z' ? static_cast<char>(c - 'A' + 'a') : c;
}

// find_option: the value a specifier names, ignoring case and trailing
// blanks. An unknown name raises the error, and the value is then
// unspecified, which the failed statement never uses.
template <typename E, std::size_t N>
E find_option(std::string_view text, const std::array<Option<E>, N>& options, E unspecified,
              IoStatus& status, std::string_view message) {
    while (!text.empty() && text.back() == ' ') {
        text.remove_suffix(1);
    }
    for (const Option<E>& option : options) {
        if (std::ranges::equal(text, option.name,
                               [](char a, char b) { return ascii_lower(a) == ascii_lower(b); })) {
            return option.value;
        }
    }
    status.raise(IoError::kBadOption, message);
    return unspecified;
}

template <typename E, std::size_t N>
E open_option(std::string_view text, const std::array<Option<E>, N>& options, IoStatus& status,
              std::string_view message) {
    return text.empty() ? E::kUnspecified
                        : find_option(text, options, E::kUnspecified, status, message);
}

// compare_file_filename: whether path names the file the unit is
// connected to.
bool same_file(const Unit& unit, std::string_view file) {
    const std::string path = file_path(file);
    struct stat info{};
    int result = 0;
    do {
        result = ::stat(path.c_str(), &info);
    } while (result == -1 && errno == EINTR);
    return result == 0 && info.st_dev == unit.device && info.st_ino == unit.inode;
}

// edit_modes: OPEN of a connected unit may change only its position and
// its modes of formatted transfer.
void edit_modes(Unit& unit, const UnitFlags& flags, const OpenSpec& spec, IoStatus& status) {
    if (flags.status != Status::kUnspecified && flags.status != Status::kOld &&
        unit.flags.status != flags.status) {
        status.raise(IoError::kBadOption, "Cannot change STATUS parameter in OPEN statement");
    }
    if (flags.access != Access::kUnspecified && unit.flags.access != flags.access) {
        status.raise(IoError::kBadOption, "Cannot change ACCESS parameter in OPEN statement");
    }
    if (flags.form != Form::kUnspecified && unit.flags.form != flags.form) {
        status.raise(IoError::kBadOption, "Cannot change FORM parameter in OPEN statement");
    }
    if (spec.recl != 0 && spec.recl != unit.recl) {
        status.raise(IoError::kBadOption, "Cannot change RECL parameter in OPEN statement");
    }
    if (flags.action != Action::kUnspecified && unit.flags.action != flags.action) {
        status.raise(IoError::kBadOption, "Cannot change ACTION parameter in OPEN statement");
    }
    // SCRATCH passes, as a GNU extension.
    if (flags.status == Status::kNew || flags.status == Status::kReplace) {
        status.raise(IoError::kBadOption, "OPEN statement must have a STATUS of OLD or UNKNOWN");
    }
    if (!status.ok()) {
        return;
    }
    switch (flags.position) {
        case Position::kRewind:
            if (unit.stream->seek(0, SEEK_SET) != 0) {
                status.raise(IoError::kOs);
                break;
            }
            unit.current_record = false;
            unit.last_record = 0;
            test_endfile(unit);
            break;
        case Position::kAppend:
            if (unit.stream->seek(0, SEEK_END) < 0) {
                status.raise(IoError::kOs);
                break;
            }
            if (flags.access != Access::kStream) {
                unit.current_record = false;
            }
            unit.endfile = Endfile::kAt;
            break;
        default:
            break;
    }
}

// already_open: OPEN of a connected unit with FILE= naming another file
// closes it first.
void already_open(UnitTable& units, Unit& unit, UnitFlags& flags, const Connection& connection,
                  const OpenSpec& spec, IoStatus& status) {
    if (connection.file && !same_file(unit, *connection.file)) {
        if (unit.stream->close() == -1) {
            status.raise(IoError::kOs, "Error closing file in OPEN statement");
            return;
        }
        unit.stream.reset();
        unit.filename.clear();
        (void)units.connect(unit, flags, connection, status);
        return;
    }
    edit_modes(unit, flags, spec, status);
}

// formatted_backspace: back to the start of the record before the newline
// that ends the previous one.
void formatted_backspace(Unit& unit, IoStatus& status) {
    std::array<char, kReadChunk> chunk{};
    Offset base = unit.stream->tell() - 1;
    bool found = false;
    do {
        Offset n = std::min(base, kReadChunk);
        base -= n;
        if (unit.stream->seek(base, SEEK_SET) < 0 || unit.stream->read(chunk.data(), n) != n) {
            status.raise(IoError::kOs);
            return;
        }
        while (n > 0 && !found) {
            n--;
            if (chunk[static_cast<std::size_t>(n)] == '\n') {
                base += n + 1;
                found = true;
            }
        }
    } while (!found && base != 0);
    if (unit.stream->seek(base, SEEK_SET) < 0) {
        status.raise(IoError::kOs);
        return;
    }
    unit.last_record--;
    unit.endfile = Endfile::kNo;
    unit.last_char = EOF - 1;
}

// unformatted_backspace: back over the record markers of each subrecord.
void unformatted_backspace(Unit& unit, IoStatus& status) {
    bool continued = false;
    do {
        std::array<char, kRecordMarker> marker{};
        if (unit.stream->seek(-kRecordMarker, SEEK_CUR) < 0 ||
            unit.stream->read(marker.data(), kRecordMarker) != kRecordMarker) {
            status.raise(IoError::kOs);
            return;
        }
        std::int32_t m4 = 0;
        std::copy_n(marker.data(), kRecordMarker, reinterpret_cast<char*>(&m4));
        Offset m = m4;
        continued = m < 0;
        if (continued) {
            m = -m;
        }
        if (unit.stream->seek(-m - 2 * kRecordMarker, SEEK_CUR) < 0) {
            status.raise(IoError::kOs);
            return;
        }
    } while (continued);
    unit.last_record--;
}

// inquire_via_unit, for a unit found by number or by file.
Inquiry inquire_via_unit(const Unit* unit, int number) {
    Inquiry inquiry;
    inquiry.exist = unit != nullptr || number >= 0;
    inquiry.opened = unit != nullptr;
    inquiry.number = unit != nullptr ? unit->number : -1;
    inquiry.named = unit != nullptr && unit->flags.status != Status::kScratch;
    if (!inquiry.named) {
        return inquiry;
    }
    inquiry.name = unit->filename;
    // The preconnected units are named after their terminal, if any.
    if ((unit->number == kStdinUnit || unit->number == kStdoutUnit ||
         unit->number == kStderrUnit) &&
        unit->stream != nullptr) {
        std::array<char, kReadChunk> name{};
        if (::ttyname_r(unit->stream->fd(), name.data(), name.size()) == 0) {
            inquiry.name = name.data();
        }
    }
    return inquiry;
}

}  // namespace

void open_unit(UnitTable& units, const OpenSpec& spec, IoStatus& status) {
    UnitFlags flags;
    flags.access =
        open_option(spec.access, kAccessOptions, status, "Bad ACCESS parameter in OPEN statement");
    flags.action =
        open_option(spec.action, kActionOptions, status, "Bad ACTION parameter in OPEN statement");
    flags.form =
        open_option(spec.form, kFormOptions, status, "Bad FORM parameter in OPEN statement");
    flags.position = open_option(spec.position, kPositionOptions, status,
                                 "Bad POSITION parameter in OPEN statement");
    flags.status =
        open_option(spec.status, kStatusOptions, status, "Bad STATUS parameter in OPEN statement");
    if (flags.position != Position::kUnspecified && flags.access == Access::kDirect) {
        status.raise(IoError::kBadOption, "Cannot use POSITION with direct access files");
    }
    if (flags.access == Access::kAppend) {
        if (flags.position != Position::kUnspecified && flags.position != Position::kAppend) {
            status.raise(IoError::kBadOption,
                         "Conflicting ACCESS and POSITION flags in OPEN statement");
        }
        flags.access = Access::kSequential;
        flags.position = Position::kAppend;
    }
    if (flags.position == Position::kUnspecified) {
        flags.position = Position::kAsis;
    }
    if (!status.ok()) {
        return;
    }
    // Negative numbers belong to NEWUNIT=, which this interface never gives.
    if (spec.unit < 0 && units.find(spec.unit) == nullptr) {
        status.raise(IoError::kBadOption, "Bad unit number in OPEN statement");
        return;
    }
    const Connection connection{
        .file = spec.file.empty() ? std::nullopt : std::optional<std::string_view>(spec.file),
        .recl = spec.recl != 0 ? std::optional<Offset>(spec.recl) : std::nullopt,
    };
    Unit& unit = units.find_or_create(spec.unit);
    if (unit.stream == nullptr) {
        (void)units.connect(unit, flags, connection, status);
    } else {
        already_open(units, unit, flags, connection, spec, status);
    }
}

void close_unit(UnitTable& units, int number, std::string_view close_status, IoStatus& status) {
    CloseStatus what = CloseStatus::kUnspecified;
    if (!close_status.empty()) {
        what = find_option(close_status, kCloseStatusOptions, CloseStatus::kUnspecified, status,
                           "Bad STATUS parameter in CLOSE statement");
        if (!status.ok()) {
            return;
        }
    }
    // Closing a unit that is not connected does nothing.
    Unit* unit = units.find(number);
    if (unit == nullptr) {
        return;
    }
    if (unit->flags.status == Status::kScratch) {
        if (what == CloseStatus::kKeep) {
            status.raise(IoError::kBadOption, "Can't KEEP a scratch file on CLOSE");
        }
    } else if (what == CloseStatus::kDelete && std::remove(unit->filename.c_str()) != 0) {
        status.raise(IoError::kOs, "File cannot be deleted");
    }
    (void)units.close(*unit);
}

void rewind_unit(UnitTable& units, int number, IoStatus& status) {
    Unit* unit = units.find(number);
    if (unit == nullptr) {
        return;
    }
    if (unit->flags.access == Access::kDirect) {
        status.raise(IoError::kBadOption, "Cannot REWIND a file opened for DIRECT access");
    } else {
        (void)fbuf_reset(*unit);
        unit->last_record = 0;
        if (unit->stream->seek(0, SEEK_SET) < 0) {
            status.raise(IoError::kOs);
            return;
        }
        // An empty file, such as /dev/null, is at its end.
        unit->endfile = unit->stream->size() == 0 ? Endfile::kAt : Endfile::kNo;
        unit->current_record = false;
        unit->strm_pos = 1;
        unit->read_bad = false;
        unit->last_char = EOF - 1;
    }
    unit->flags.position = Position::kRewind;
}

void backspace_unit(UnitTable& units, int number, IoStatus& status) {
    Unit* unit = units.find(number);
    if (unit == nullptr) {
        status.raise(IoError::kBadUnit);
        return;
    }
    if (unit->flags.access == Access::kDirect) {
        status.raise(IoError::kOptionConflict, "Cannot BACKSPACE a file opened for DIRECT access");
        return;
    }
    if (unit->flags.access == Access::kStream && unit->flags.form == Form::kUnformatted) {
        status.raise(IoError::kOptionConflict, "Cannot BACKSPACE an unformatted stream file");
        return;
    }
    if (unit->flags.form == Form::kFormatted) {
        const std::ptrdiff_t pos = fbuf_reset(*unit);
        if (pos != 0) {
            (void)unit->stream->seek(pos, SEEK_CUR);
        }
    }
    // After the end of the file, BACKSPACE goes back before it.
    if (unit->endfile == Endfile::kAfter) {
        unit->endfile = Endfile::kAt;
        unit->flags.position = Position::kAppend;
        (void)unit->stream->flush();
        return;
    }
    if (unit->stream->tell() == 0) {
        unit->flags.position = Position::kRewind;
        return;
    }
    if (unit->mode == Mode::kWriting) {
        (void)unit_truncate(*unit, unit->stream->tell(), status);
        unit->mode = Mode::kReading;
    }
    if (unit->flags.form == Form::kFormatted) {
        formatted_backspace(*unit, status);
    } else {
        unformatted_backspace(*unit, status);
    }
    unit->flags.position = Position::kUnspecified;
    unit->endfile = Endfile::kNo;
    unit->current_record = false;
    unit->bytes_left = 0;
}

void flush_unit(UnitTable& units, int number, IoStatus& status) {
    Unit* unit = units.find(number);
    if (unit == nullptr) {
        status.raise(-static_cast<int>(IoError::kBadUnit),
                     "Specified UNIT in FLUSH is not connected");
        return;
    }
    if (unit->flags.form == Form::kFormatted) {
        (void)fbuf_flush(*unit, unit->mode);
    }
    (void)unit->stream->flush();
    unit->last_char = EOF - 1;
}

Inquiry inquire_unit(const UnitTable& units, int number) {
    return inquire_via_unit(units.find(number), number);
}

Inquiry inquire_file(const UnitTable& units, std::string_view file) {
    const std::string path = file_path(file);
    if (const Unit* unit = units.find_file(path); unit != nullptr) {
        // gfortran's unit number for INQUIRE by file is 0.
        return inquire_via_unit(unit, 0);
    }
    Inquiry inquiry;
    inquiry.exist = ::access(path.c_str(), F_OK) == 0;
    inquiry.opened = false;
    inquiry.number = -1;
    inquiry.named = true;
    inquiry.name = std::string(file);
    // NAME= is blank padded, so its trailing blanks carry no information.
    inquiry.name.erase(inquiry.name.find_last_not_of(' ') + 1);
    return inquiry;
}

}  // namespace barracuda::fortran::detail
