#include "fortran/unit.hpp"

#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

#include <cerrno>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <utility>

namespace barracuda::fortran::detail {

namespace {

constexpr std::size_t kStderrBufferSize = 256;
constexpr mode_t kCreateMode = S_IRUSR | S_IWUSR | S_IRGRP | S_IWGRP | S_IROTH | S_IWOTH;

int open_retrying(const std::string& path, int flags) {
    int fd = -1;
    do {
        fd = ::open(path.c_str(), flags, kCreateMode);  // NOLINT(cppcoreguidelines-pro-type-vararg)
    } while (fd == -1 && errno == EINTR);
    return fd;
}

// regular_file2: opens with the access ACTION= asks for, or else the best
// one the file allows, recording it in flags.
int open_regular(const std::string& path, UnitFlags& flags) {
    int rwflag = O_RDWR;
    if (flags.action == Action::kRead) {
        rwflag = O_RDONLY;
    } else if (flags.action == Action::kWrite) {
        rwflag = O_WRONLY;
    }
    int crflag = 0;
    switch (flags.status) {
        case Status::kNew:
            crflag = O_CREAT | O_EXCL;
            break;
        case Status::kUnknown:
            crflag = rwflag == O_RDONLY ? 0 : O_CREAT;
            break;
        case Status::kReplace:
            crflag = O_CREAT | O_TRUNC;
            break;
        default:
            break;
    }
    crflag |= O_CLOEXEC;
    int fd = open_retrying(path, rwflag | crflag);
    if (flags.action != Action::kUnspecified) {
        return fd;
    }
    if (fd >= 0) {
        flags.action = Action::kReadWrite;
        return fd;
    }
    if (errno != EACCES && errno != EPERM && errno != EROFS) {
        return fd;
    }
    const int crflag2 = flags.status == Status::kUnknown ? crflag & ~O_CREAT : crflag;
    fd = open_retrying(path, O_RDONLY | crflag2);
    if (fd >= 0) {
        flags.action = Action::kRead;
        return fd;
    }
    if (errno != EACCES && errno != EPERM && errno != ENOENT) {
        return fd;
    }
    fd = open_retrying(path, O_WRONLY | crflag);
    if (fd >= 0) {
        flags.action = Action::kWrite;
    }
    return fd;
}

// tempfile_open: a new file only the owner may use, in directory.
int open_temporary(const char* directory, std::string& name) {
    if (directory == nullptr) {
        return -1;
    }
    const std::string_view dir(directory);
    name = dir;
    if (!dir.empty() && dir.back() != '/') {
        name += '/';
    }
    name += "gfortrantmpXXXXXX";
    const mode_t mask = ::umask(S_IXUSR | S_IRWXG | S_IRWXO);
    int fd = -1;
    do {
        fd = ::mkostemp(name.data(), O_CLOEXEC);
    } while (fd == -1 && errno == EINTR);
    const int error = errno;
    (void)::umask(mask);
    errno = error;
    return fd;
}

// tempfile: in $TMPDIR, or else in P_tmpdir, as gfortran does.
int open_scratch(std::string& name) {
    const int fd = open_temporary(::secure_getenv("TMPDIR"), name);
    if (fd != -1) {
        return fd;
    }
    return open_temporary(P_tmpdir, name);
}

// fix_fd: keeps a new file off the standard descriptors, which a program
// that closed them would otherwise reuse for it.
int fix_fd(int fd) {
    bool input = false;
    bool output = false;
    bool error = false;
    if (fd == STDIN_FILENO) {
        fd = ::dup(fd);
        input = true;
    }
    if (fd == STDOUT_FILENO) {
        fd = ::dup(fd);
        output = true;
    }
    if (fd == STDERR_FILENO) {
        fd = ::dup(fd);
        error = true;
    }
    if (input) {
        (void)::close(STDIN_FILENO);
    }
    if (output) {
        (void)::close(STDOUT_FILENO);
    }
    if (error) {
        (void)::close(STDERR_FILENO);
    }
    return fd;
}

void identify(Unit& unit) {
    struct stat info{};
    const int fd = unit.stream->fd();
    if (fd < 0 || ::fstat(fd, &info) != 0) {
        unit.device = static_cast<dev_t>(-1);
        unit.inode = static_cast<ino_t>(-1);
        return;
    }
    unit.device = info.st_dev;
    unit.inode = info.st_ino;
}

}  // namespace

std::string file_path(std::string_view file) {
    while (!file.empty() && file.back() == ' ') {
        file.remove_suffix(1);
    }
    return std::string(file.substr(0, file.find('\0')));
}

UnitTable::UnitTable() {
    preconnect(kStdinUnit, STDIN_FILENO, Action::kRead, Endfile::kNo, 0, "stdin");
    preconnect(kStdoutUnit, STDOUT_FILENO, Action::kWrite, Endfile::kAt, 0, "stdout");
    preconnect(kStderrUnit, STDERR_FILENO, Action::kWrite, Endfile::kAt, kStderrBufferSize,
               "stderr");
}

void UnitTable::preconnect(int number, int fd, Action action, Endfile endfile, std::size_t buffer,
                           std::string_view name) {
    auto unit = std::make_unique<Unit>();
    unit->number = number;
    unit->stream = fd_to_stream(fd, false);
    identify(*unit);
    unit->flags.action = action;
    unit->flags.access = Access::kSequential;
    unit->flags.form = Form::kFormatted;
    unit->flags.status = Status::kOld;
    unit->flags.blank = Blank::kNull;
    unit->flags.pad = Pad::kYes;
    unit->flags.position = Position::kAsis;
    unit->flags.sign = Sign::kProcDefined;
    unit->flags.decimal = Decimal::kPoint;
    // init_units leaves DELIM= of standard error zero, which is NONE.
    unit->flags.delim = number == kStderrUnit ? Delim::kNone : Delim::kUnspecified;
    unit->flags.round = Round::kProcDefined;
    unit->recl = kDefaultRecl;
    unit->endfile = endfile;
    unit->filename = name;
    unit->fbuf = std::make_unique<FormatBuffer>(buffer);
    units_[number] = std::move(unit);
}

Unit* UnitTable::find(int number) {
    const auto it = units_.find(number);
    return it == units_.end() ? nullptr : it->second.get();
}

const Unit* UnitTable::find(int number) const {
    const auto it = units_.find(number);
    return it == units_.end() ? nullptr : it->second.get();
}

Unit& UnitTable::find_or_create(int number) {
    auto& unit = units_[number];
    if (!unit) {
        unit = std::make_unique<Unit>();
        unit->number = number;
    }
    return *unit;
}

const Unit* UnitTable::find_file(const std::string& path) const {
    struct stat info{};
    int result = 0;
    do {
        result = ::stat(path.c_str(), &info);
    } while (result == -1 && errno == EINTR);
    if (result < 0) {
        return nullptr;
    }
    for (const auto& [number, unit] : units_) {
        if (unit->stream != nullptr && !unit->internal() && unit->device == info.st_dev &&
            unit->inode == info.st_ino) {
            return unit.get();
        }
    }
    return nullptr;
}

Unit* UnitTable::connect(Unit& unit, UnitFlags& flags, const Connection& spec, IoStatus& status) {
    auto fail = [&](IoError family, std::string_view message) -> Unit* {
        status.raise(family, message);
        (void)close(unit);
        return nullptr;
    };
    if (flags.access == Access::kUnspecified) {
        flags.access = Access::kSequential;
    }
    if (flags.form == Form::kUnspecified) {
        flags.form = flags.access == Access::kSequential ? Form::kFormatted : Form::kUnformatted;
    }
    if (flags.status == Status::kUnspecified) {
        flags.status = Status::kUnknown;
    }
    // OPEN has no BLANK=, PAD=, DECIMAL=, ROUND= or SIGN=, so each takes
    // its default, and none conflicts with FORM='UNFORMATTED'.
    if (flags.blank == Blank::kUnspecified) {
        flags.blank = Blank::kNull;
    }
    if (flags.pad == Pad::kUnspecified) {
        flags.pad = Pad::kYes;
    }
    if (flags.decimal == Decimal::kUnspecified) {
        flags.decimal = Decimal::kPoint;
    }
    if (flags.round == Round::kUnspecified) {
        flags.round = Round::kProcDefined;
    }
    if (flags.sign == Sign::kUnspecified) {
        flags.sign = Sign::kProcDefined;
    }
    // POSITION= cannot conflict with DIRECT access here: OPEN has refused
    // the two together, and a data transfer connects for sequential access.
    if (flags.position == Position::kUnspecified) {
        flags.position = Position::kAsis;
    }
    if (flags.access == Access::kDirect && !spec.recl) {
        return fail(IoError::kMissingOption, "Missing RECL parameter in OPEN statement");
    }
    if (spec.recl && *spec.recl <= 0) {
        return fail(IoError::kBadOption, "RECL parameter is non-positive in OPEN statement");
    }
    const bool scratch = flags.status == Status::kScratch;
    std::string path;
    if (scratch) {
        if (spec.file) {
            return fail(IoError::kBadOption,
                        "FILE parameter must not be present in OPEN statement");
        }
    } else if (spec.file) {
        path = file_path(*spec.file);
    } else {
        path = "fort." + std::to_string(unit.number);
    }
    if ((unit.number == kStdinUnit || unit.number == kStdoutUnit || unit.number == kStderrUnit) &&
        spec.file) {
        unit.fbuf.reset();
    }
    int fd = -1;
    if (scratch) {
        fd = open_scratch(path);
        if (flags.action == Action::kUnspecified) {
            flags.action = Action::kReadWrite;
        }
        if (fd >= 0) {
            (void)::unlink(path.c_str());
        }
    } else {
        fd = open_regular(path, flags);
    }
    if (fd < 0) {
        const int error = errno;
        const std::string message = "Cannot open file '" + path + "': " + os_message(error);
        errno = error;
        return fail(IoError::kOs, message);
    }
    unit.stream = fd_to_stream(fix_fd(fd), flags.form == Form::kUnformatted);
    identify(unit);
    if (flags.status == Status::kNew || flags.status == Status::kReplace) {
        flags.status = Status::kOld;
    }
    unit.flags = flags;
    unit.read_bad = false;
    unit.endfile = Endfile::kNo;
    unit.last_record = 0;
    unit.current_record = false;
    unit.mode = Mode::kReading;
    unit.maxrec = 0;
    unit.bytes_left = 0;
    if (flags.position == Position::kAppend) {
        if (unit.stream->seek(0, SEEK_END) < 0) {
            return fail(IoError::kOs, {});
        }
        unit.endfile = Endfile::kAt;
    }
    if (spec.recl) {
        unit.flags.has_recl = true;
        unit.recl = *spec.recl;
        unit.recl_subrecord = unit.recl;
        unit.bytes_left = unit.recl;
    } else {
        unit.flags.has_recl = false;
        unit.recl = kDefaultRecl;
        unit.recl_subrecord = kMaxSubrecordLength;
    }
    if (flags.access == Access::kDirect) {
        unit.maxrec = kMaxOffset / unit.recl;
    }
    if (flags.access == Access::kStream) {
        unit.maxrec = kMaxOffset;
        // F2018 12.10.2.26: RECL of a stream connection is -2.
        unit.recl = -2;
        unit.bytes_left = 1;
        unit.strm_pos = unit.stream->tell() + 1;
    }
    unit.filename = path;
    test_endfile(unit);
    if (flags.form == Form::kFormatted) {
        unit.fbuf =
            std::make_unique<FormatBuffer>(spec.recl ? static_cast<std::size_t>(*spec.recl) : 0);
    } else {
        unit.fbuf.reset();
    }
    return &unit;
}

int UnitTable::close(Unit& unit) {
    const int rc = unit.stream == nullptr ? 0 : static_cast<int>(unit.stream->close() == -1);
    units_.erase(unit.number);
    return rc;
}

void UnitTable::close_all() {
    while (!units_.empty()) {
        (void)close(*units_.begin()->second);
    }
}

void UnitTable::flush_all() {
    for (auto& entry : units_) {
        if (entry.second->stream != nullptr) {
            (void)entry.second->stream->flush();
        }
    }
}

int unit_truncate(Unit& unit, Offset pos, IoStatus& status) {
    if (unit.flags.form == Form::kFormatted) {
        if (unit.mode == Mode::kReading) {
            pos += fbuf_reset(unit);
        } else {
            (void)fbuf_flush(unit, unit.mode);
        }
    }
    const int ret = unit.stream->truncate(pos);
    if (ret != 0) {
        status.raise(IoError::kOs);
    } else {
        unit.endfile = Endfile::kAt;
        unit.flags.position = Position::kAppend;
    }
    return ret;
}

void test_endfile(Unit& unit) {
    if (unit.endfile == Endfile::kNo) {
        const Offset size = unit.stream->size();
        if (size == 0 || size == unit.stream->tell()) {
            unit.endfile = Endfile::kAt;
        }
    }
}

}  // namespace barracuda::fortran::detail
