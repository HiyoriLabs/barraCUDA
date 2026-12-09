#include "fortran/transfer.hpp"

#include <unistd.h>

#include <algorithm>
#include <array>
#include <cstdio>
#include <cstring>
#include <memory>
#include <utility>

namespace barracuda::fortran::detail {

namespace {

// The unit number newunit_alloc gives the first internal unit.
constexpr int kInternalUnitNumber = -10;

// sset: nbyte copies of c, written in chunks of 256.
Offset sset(Stream& stream, char c, Offset nbyte) {
    constexpr Offset kChunk = 256;
    std::array<char, kChunk> chunk{};
    chunk.fill(c);
    Offset left = nbyte;
    while (left > 0) {
        const Offset trans = stream.write(chunk.data(), std::min(left, kChunk));
        if (trans <= 0) {
            return trans;
        }
        left -= trans;
    }
    return nbyte - left;
}

// flush_if_preconnected: C code may have buffered output on the same
// descriptors.
void flush_if_preconnected(const Stream& stream) {
    if (stream.fd() == STDOUT_FILENO) {
        (void)std::fflush(stdout);
    } else if (stream.fd() == STDERR_FILENO) {
        (void)std::fflush(stderr);
    }
}

// is_trim_ok: without a slash or BZ in the format, which may make trailing
// blanks count, they are not part of the record an internal READ reads.
bool trim_ok(std::string_view format) {
    if (format == "*") {
        return true;
    }
    for (std::size_t i = 0; i < format.size(); ++i) {
        if (format[i] == '/') {
            return false;
        }
        if ((format[i] == 'b' || format[i] == 'B') && i + 1 < format.size() &&
            (format[i + 1] == 'z' || format[i + 1] == 'Z')) {
            return false;
        }
    }
    return true;
}

}  // namespace

TransferState::TransferState(UnitTable& units, int unit, const Statement& statement)
    : status_(statement.handles, &units), units_(&units), mode_(statement.mode) {
    unit_ = get_external_unit(unit, statement.format.has_value());
    if (unit_ != nullptr) {
        begin(statement);
    }
}

TransferState::TransferState(std::span<char> record, const Statement& statement)
    : status_(statement.handles, nullptr), mode_(statement.mode) {
    set_internal_unit(std::make_unique<MemoryStream>(record.data(), record.size()), record.size());
    begin(statement);
}

TransferState::TransferState(std::string_view record, const Statement& statement)
    : status_(statement.handles, nullptr), mode_(statement.mode) {
    if (trim_ok(statement.format.value_or("*"))) {
        record = record.substr(0, record.find_last_not_of(' ') + 1);
    }
    if (record.data() == nullptr) {
        // An empty record still has a place to read from.
        record = "";
    }
    set_internal_unit(std::make_unique<MemoryStream>(record.data(), record.size()), record.size());
    begin(statement);
}

Unit* TransferState::get_external_unit(int number, bool formatted) {
    if (number < 0) {
        status_.raise(IoError::kBadOption,
                      "Unit number is negative and unit was not already opened with "
                      "OPEN(NEWUNIT=...)");
        return nullptr;
    }
    Unit& unit = units_->find_or_create(number);
    if (unit.stream != nullptr) {
        return &unit;
    }
    UnitFlags flags;
    flags.access = Access::kSequential;
    flags.action = Action::kReadWrite;
    flags.form = formatted ? Form::kUnspecified : Form::kUnformatted;
    flags.status = Status::kUnknown;
    return units_->connect(unit, flags, Connection{}, status_);
}

// set_internal_unit.
void TransferState::set_internal_unit(std::unique_ptr<MemoryStream> stream, std::size_t length) {
    internal_ = std::make_unique<Unit>();
    Unit& unit = *internal_;
    unit.number = kInternalUnitNumber;
    unit.recl = static_cast<Offset>(length);
    unit.memory = stream.get();
    unit.stream = std::move(stream);
    unit.bytes_left = unit.recl;
    unit.flags.access = Access::kSequential;
    unit.flags.action = Action::kReadWrite;
    unit.flags.blank = Blank::kNull;
    unit.flags.form = Form::kFormatted;
    unit.flags.pad = Pad::kYes;
    unit.flags.status = Status::kUnspecified;
    unit.flags.sign = Sign::kProcDefined;
    unit.flags.decimal = Decimal::kPoint;
    unit.flags.delim = Delim::kUnspecified;
    unit.flags.round = Round::kProcDefined;
    unit_ = internal_.get();
}

// data_transfer_init, once the unit is known.
void TransferState::begin(const Statement& statement) {
    const bool reading = mode_ == Mode::kReading;
    if (reading && unit_->flags.action == Action::kWrite) {
        status_.raise(IoError::kBadAction, "Cannot read from file opened for WRITE");
        return;
    }
    if (!reading && unit_->flags.action == Action::kRead) {
        status_.raise(IoError::kBadAction, "Cannot write to file opened for READ");
        return;
    }
    list_ = statement.format == "*";
    if (list_ && reading) {
        list_reader_.emplace(*this);
    } else if (list_) {
        list_writer_.emplace(*this);
    }
    if (statement.format && !list_) {
        const std::string_view text = *statement.format;
        std::shared_ptr<const ParsedFormat> parsed;
        // Internal units parse their format every time.
        const bool cache = !unit_->internal();
        if (cache) {
            parsed = unit_->formats.find(text);
        }
        if (parsed != nullptr) {
            format_.emplace(std::move(parsed));
        } else {
            parsed = std::make_shared<const ParsedFormat>(text, mode_);
            if (cache) {
                unit_->formats.save(parsed);
            }
            format_.emplace(parsed);
            if (!parsed->error().empty()) {
                format_->parse_error(status_);
            }
        }
    }
    if (unit_->flags.form == Form::kUnformatted && statement.format) {
        status_.raise(IoError::kOptionConflict, "Format present for UNFORMATTED data transfer");
        return;
    }
    if (unit_->flags.form == Form::kFormatted && !statement.format) {
        status_.raise(IoError::kOptionConflict, "Missing format for FORMATTED data transfer");
        return;
    }
    rec_ = statement.rec;
    if (unit_->flags.access == Access::kDirect && rec_ == 0) {
        status_.raise(IoError::kMissingOption,
                      "Direct access data transfer requires record number");
        return;
    }
    if (unit_->flags.access == Access::kSequential) {
        if (rec_ != 0) {
            status_.raise(IoError::kOptionConflict,
                          "Record number not allowed for sequential access data transfer");
            return;
        }
        if (unit_->endfile == Endfile::kAfter) {
            status_.raise(IoError::kOptionConflict,
                          "Sequential READ or WRITE not allowed after EOF marker, possibly use "
                          "REWIND or BACKSPACE");
            return;
        }
    }
    modes_.decimal = unit_->flags.decimal;
    modes_.round = unit_->flags.round;
    modes_.sign = unit_->flags.sign;
    modes_.blank = unit_->flags.blank;
    modes_.delim = unit_->flags.delim;
    modes_.pad = unit_->flags.pad;
    if (unit_->flags.form == Form::kFormatted) {
        kind_ = list_ ? Kind::kList : Kind::kFormatted;
    } else {
        kind_ = Kind::kUnformatted;
    }
    begin_worker();
}

// data_transfer_init_worker.
void TransferState::begin_worker() {
    const bool reading = mode_ == Mode::kReading;
    if (reading && list_) {
        unit_->last_char = EOF - 1;
    }
    if (mode_ != unit_->mode && !unit_->internal()) {
        const std::ptrdiff_t pos = fbuf_reset(*unit_);
        if (pos != 0) {
            (void)unit_->stream->seek(pos, SEEK_CUR);
        }
        (void)unit_->stream->flush();
    }
    if (rec_ != 0) {
        if (rec_ <= 0) {
            status_.raise(IoError::kBadOption, "Record number must be positive");
            return;
        }
        if (rec_ >= unit_->maxrec) {
            status_.raise(IoError::kBadOption, "Record number too large");
            return;
        }
        if (unit_->flags.form == Form::kFormatted) {
            (void)fbuf_reset(*unit_);
        }
        const Offset start = (Offset{rec_} - 1) * unit_->recl;
        if (reading && start >= unit_->stream->size()) {
            status_.raise(IoError::kBadOption, "Non-existing record number");
            return;
        }
        if (unit_->stream->seek(start, SEEK_SET) < 0) {
            status_.raise(IoError::kOs);
            return;
        }
        if (unit_->flags.access == Access::kStream) {
            status_.raise(IoError::kOptionConflict,
                          "Record number not allowed for stream access data transfer");
            return;
        }
    }
    if (!unit_->internal()) {
        flush_if_preconnected(*unit_->stream);
    }
    unit_->mode = mode_;
    pre_position();
    if (reading) {
        if (unit_->read_bad && !stream_io()) {
            status_.raise(IoError::kBadOption, "Cannot READ after a nonadvancing WRITE");
            return;
        }
    } else if (!seen_dollar_) {
        unit_->read_bad = true;
    }
    if (kind_ == Kind::kFormatted) {
        item_count_++;
        if (reading) {
            formatted_read(nullptr);
        } else {
            formatted_write(nullptr);
        }
    }
}

void TransferState::transfer(const Item& item) {
    if (!status_.ok()) {
        return;
    }
    switch (kind_) {
        case Kind::kFormatted:
            item_count_++;
            if (mode_ == Mode::kReading) {
                formatted_read(&item);
            } else {
                formatted_write(&item);
            }
            break;
        case Kind::kList:
            item_count_++;
            if (mode_ == Mode::kReading) {
                list_reader().read(item);
            } else {
                list_writer().write(item);
                (void)fbuf_flush_list(*unit_, Mode::kListWriting);
            }
            break;
        case Kind::kUnformatted:
            if (mode_ == Mode::kReading) {
                unformatted_read(item);
            } else {
                unformatted_write(item);
            }
            break;
        case Kind::kNone:
            break;
    }
}

int TransferState::finish() {
    if (!finished_) {
        finished_ = true;
        if (mode_ == Mode::kReading) {
            // st_read_done.
            finalize();
        } else {
            write_done();
        }
    }
    return status_.iostat();
}

FileMode TransferState::current_mode() const {
    const bool formatted = unit_->flags.form == Form::kFormatted;
    switch (unit_->flags.access) {
        case Access::kDirect:
            return formatted ? FileMode::kFormattedDirect : FileMode::kUnformattedDirect;
        case Access::kSequential:
            return formatted ? FileMode::kFormattedSequential : FileMode::kUnformattedSequential;
        case Access::kStream:
            return formatted ? FileMode::kFormattedStream : FileMode::kUnformattedStream;
        default:
            return FileMode::kFormattedUnspecified;
    }
}

char* TransferState::write_block(std::size_t length) {
    const auto len = static_cast<Offset>(length);
    if (!stream_io()) {
        if (unit_->bytes_left < len) {
            // Standard output and error have no record length unless one
            // was given on OPEN.
            if ((unit_->number == kStdoutUnit || unit_->number == kStderrUnit) &&
                unit_->recl == kDefaultRecl) {
                unit_->bytes_left = unit_->recl;
            } else {
                status_.raise(IoError::kEor);
                return nullptr;
            }
        }
        unit_->bytes_left -= len;
    }
    char* dest = nullptr;
    if (unit_->internal()) {
        dest = unit_->memory->alloc_w(length);
        if (dest == nullptr) {
            status_.raise(IoError::kEnd);
            return nullptr;
        }
    } else {
        dest = unit_->fbuf->alloc(length);
    }
    unit_->strm_pos += len;
    return dest;
}

void TransferState::pre_position() {
    if (unit_->current_record) {
        return;
    }
    switch (current_mode()) {
        case FileMode::kUnformattedSequential:
            if (mode_ == Mode::kReading) {
                us_read(false);
            } else {
                us_write(false);
            }
            break;
        case FileMode::kFormattedSequential:
        case FileMode::kFormattedDirect:
        case FileMode::kUnformattedDirect:
            unit_->bytes_left = unit_->recl;
            break;
        default:
            break;
    }
    unit_->current_record = true;
}

void TransferState::next_record(bool done) {
    unit_->read_bad = false;
    if (mode_ == Mode::kReading) {
        next_record_r();
    } else {
        next_record_w(done);
    }
    (void)fbuf_flush(*unit_, mode_);
    if (!stream_io()) {
        if (done) {
            unit_->flags.position = Position::kUnspecified;
        }
        unit_->current_record = false;
        if (unit_->flags.access == Access::kDirect) {
            const Offset fp = unit_->stream->tell();
            unit_->last_record = (fp + unit_->recl) / unit_->recl - 1;
        } else {
            unit_->last_record++;
        }
    }
    if (!done) {
        pre_position();
    }
    (void)unit_->stream->markeor();
}

void TransferState::next_record_w(bool done) {
    const Offset max_pos = max_pos_;
    max_pos_ = 0;
    skips_ = 0;
    pending_spaces_ = 0;
    switch (current_mode()) {
        case FileMode::kFormattedDirect:
            if (unit_->bytes_left == 0) {
                break;
            }
            (void)fbuf_seek(*unit_, 0, SEEK_END);
            (void)fbuf_flush(*unit_, Mode::kWriting);
            if (sset(*unit_->stream, ' ', unit_->bytes_left) != unit_->bytes_left) {
                status_.raise(IoError::kOs);
            }
            break;
        case FileMode::kUnformattedDirect:
            // The rest of the record is zero bytes.
            if (unit_->bytes_left > 0 &&
                sset(*unit_->stream, '\0', unit_->bytes_left) != unit_->bytes_left) {
                status_.raise(IoError::kOs);
            }
            break;
        case FileMode::kUnformattedSequential:
            next_record_w_unf(false);
            unit_->bytes_left = unit_->recl;
            break;
        case FileMode::kFormattedSequential:
        case FileMode::kFormattedStream:
            if (unit_->internal()) {
                // The rest of the record is blank. Before the last record
                // ends, the position moves past what tabbing left behind.
                Offset length = 1;
                if (done) {
                    const Offset m = unit_->recl - unit_->bytes_left;
                    if (max_pos > m) {
                        (void)unit_->stream->seek(max_pos - m, SEEK_CUR);
                        length = unit_->recl - max_pos;
                    } else {
                        length = unit_->bytes_left;
                    }
                }
                if (length > 0) {
                    char* p = write_block(static_cast<std::size_t>(length));
                    if (p != nullptr) {
                        std::memset(p, ' ', static_cast<std::size_t>(length));
                    }
                }
            } else if (!seen_dollar_) {
                (void)fbuf_seek(*unit_, 0, SEEK_END);
                *unit_->fbuf->alloc(1) = '\n';
                if (stream_io()) {
                    unit_->strm_pos += 1;
                    if (unit_->strm_pos < unit_->stream->size()) {
                        (void)unit_truncate(*unit_, unit_->strm_pos - 1, status_);
                    }
                }
            }
            break;
        default:
            break;
    }
}

// finalize_transfer.
void TransferState::finalize() {
    if (eor_condition_) {
        status_.raise(IoError::kEor);
        return;
    }
    if (!status_.ok()) {
        if (unit_ != nullptr && current_mode() == FileMode::kUnformattedSequential) {
            unit_->current_record = false;
        }
        return;
    }
    if (unit_ == nullptr) {
        return;
    }
    if (list_ && mode_ == Mode::kReading) {
        list_reader().finish();
        return;
    }
    if (stream_io()) {
        if (unit_->flags.form == Form::kFormatted) {
            next_record(true);
        }
        return;
    }
    unit_->current_record = false;
    if (!unit_->internal() && seen_dollar_) {
        (void)fbuf_flush(*unit_, mode_);
        seen_dollar_ = false;
        return;
    }
    if (unit_->flags.form == Form::kFormatted && mode_ == Mode::kWriting && !unit_->internal()) {
        (void)fbuf_seek(*unit_, 0, SEEK_END);
    }
    unit_->last_char = EOF - 1;
    next_record(true);
}

// st_write_done.
void TransferState::write_done() {
    finalize();
    if (unit_ == nullptr || unit_->flags.access != Access::kSequential) {
        return;
    }
    switch (unit_->endfile) {
        case Endfile::kAt:
            break;
        case Endfile::kAfter:
            unit_->endfile = Endfile::kAt;
            break;
        case Endfile::kNo:
            // Whatever followed the record in the file is gone.
            if (!unit_->internal()) {
                (void)unit_truncate(*unit_, unit_->stream->tell(), status_);
            }
            unit_->endfile = Endfile::kAt;
            break;
    }
}

}  // namespace barracuda::fortran::detail
