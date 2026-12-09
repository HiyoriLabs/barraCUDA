// The input side of a data transfer statement, after libgfortran's
// io/transfer.c: the fields of a formatted record, and the end of a record
// or of the file.

#include <algorithm>
#include <array>
#include <cerrno>
#include <cstdio>

#include "fortran/transfer.hpp"

namespace barracuda::fortran::detail {

namespace {

// What a field after the end of the record reads: nothing, but not null.
constexpr char kEmptyField[1] = {};

// skip_record reads, where it cannot seek, this many bytes at a time.
constexpr Offset kSkipChunk = 4096;

}  // namespace

// read_block_form.
const char* TransferState::read_block(std::size_t* length) {
    if (!stream_io() && unit_->bytes_left < static_cast<Offset>(*length)) {
        // Standard input has no record length unless one was given.
        if (unit_->number == kStdinUnit && unit_->recl == kDefaultRecl) {
            unit_->bytes_left = unit_->recl;
        } else if (modes_.pad == Pad::kNo && !unit_->internal()) {
            status_.raise(IoError::kEor);
            return nullptr;
        }
        if (!unit_->internal() && unit_->bytes_left == 0) {
            hit_eof();
            return nullptr;
        }
        *length = static_cast<std::size_t>(unit_->bytes_left);
    }
    if (unit_->flags.form == Form::kFormatted &&
        (unit_->flags.access == Access::kSequential || unit_->flags.access == Access::kStream)) {
        const char* source = unit_->internal() ? read_sf_internal(length) : read_sf(length);
        unit_->strm_pos += static_cast<Offset>(*length) + sf_seen_eor_;
        return source;
    }
    // Direct access, where a record is never short.
    unit_->bytes_left -= static_cast<Offset>(*length);
    const std::size_t norig = *length;
    const char* source = unit_->fbuf->read(*unit_->stream, length);
    (void)fbuf_seek(*unit_, static_cast<std::ptrdiff_t>(*length), SEEK_CUR);
    if (norig != *length && modes_.pad == Pad::kNo) {
        status_.raise(IoError::kEor);
        source = nullptr;
    }
    unit_->strm_pos += static_cast<Offset>(*length);
    return source;
}

// read_sf_internal: a field of an internal record, which ends the file
// when nothing of it is left.
const char* TransferState::read_sf_internal(std::size_t* length) {
    if (unit_->recl == 0 && modes_.pad == Pad::kNo) {
        hit_eof();
    }
    const std::size_t lorig = *length;
    const char* base = unit_->memory->alloc_r(length);
    if (lorig > *length) {
        hit_eof();
        return nullptr;
    }
    unit_->bytes_left -= static_cast<Offset>(*length);
    return base;
}

// read_sf: a field of an external record, read a byte at a time so that
// the end of the line stops it. The field is shorter at the end of the
// line or the file, or at a comma in a numeric field.
const char* TransferState::read_sf(std::size_t* length) {
    if (sf_seen_eor_ != 0) {
        *length = 0;
        return kEmptyField;
    }
    FormatBuffer& fbuf = *unit_->fbuf;
    const std::size_t lorig = *length;
    std::size_t n = 0;
    bool seen_comma = false;
    bool seen_eol = false;
    while (n < *length) {
        const int q = fbuf.getc(*unit_->stream);
        if (q == EOF) {
            break;
        }
        if (q == '\n' || q == '\r') {
            see_end_of_line(q);
            // Without padding the statement ends without the value.
            if (modes_.pad == Pad::kNo) {
                status_.raise(IoError::kEor);
                return nullptr;
            }
            seen_eol = true;
            break;
        }
        if (q == ',' && sf_read_comma_) {
            seen_comma = true;
            break;
        }
        n++;
    }
    *length = n;
    // A short read without the end of the line or a comma met the end of
    // the file, which ends the statement unless part of a record was read.
    if (!seen_eol && !seen_comma && lorig > n) {
        if (n > 0) {
            at_eof_ = true;
        } else if (modes_.pad == Pad::kNo || unit_->bytes_left == unit_->recl) {
            hit_eof();
            return nullptr;
        }
    }
    unit_->bytes_left -= static_cast<Offset>(n);
    // getc may have moved the buffer, so the field is found back from the
    // position, behind the line end or comma it consumed.
    return fbuf.getptr() - n - sf_seen_eor_ - (seen_comma ? 1 : 0);
}

// The line end read_sf and read_x meet: a newline, a carriage return, or
// both.
void TransferState::see_end_of_line(int c) {
    sf_seen_eor_ = 1;
    if (seen_dollar_) {
        eor_condition_ = true;
    }
    if (c == '\r') {
        const int next = unit_->fbuf->getc(*unit_->stream);
        if (next == '\n') {
            sf_seen_eor_ = 2;
        } else if (next != EOF) {
            (void)fbuf_seek(*unit_, -1, SEEK_CUR);
        }
    }
}

// read_x: X and TR, and the moves right of T and TL. Only an internal
// record or PAD='NO' stops at the end of the record.
void TransferState::read_x(std::size_t n) {
    if ((modes_.pad == Pad::kNo || unit_->internal()) &&
        unit_->bytes_left < static_cast<Offset>(n)) {
        n = static_cast<std::size_t>(unit_->bytes_left);
    }
    if (n == 0) {
        return;
    }
    std::size_t length = n;
    if (unit_->internal()) {
        (void)unit_->memory->alloc_r(&length);
        n = std::min(n, length);
    } else {
        if (sf_seen_eor_ != 0) {
            return;
        }
        n = 0;
        while (n < length) {
            const int q = unit_->fbuf->getc(*unit_->stream);
            if (q == EOF) {
                break;
            }
            if (q == '\n' || q == '\r') {
                see_end_of_line(q);
                break;
            }
            n++;
        }
    }
    unit_->bytes_left -= static_cast<Offset>(n);
    unit_->strm_pos += static_cast<Offset>(n);
}

// hit_eof: the END condition, after which a sequential unit is past its
// endfile record. A unit already past it never reads this far, as its data
// transfer statement fails first.
void TransferState::hit_eof() {
    unit_->flags.position = Position::kAppend;
    if (unit_->flags.access != Access::kSequential) {
        unit_->endfile = Endfile::kAt;
        status_.raise(IoError::kEnd);
        unit_->current_record = false;
        return;
    }
    status_.raise(IoError::kEnd);
    if (unit_->internal()) {
        unit_->endfile = Endfile::kAt;
    } else {
        unit_->endfile = Endfile::kAfter;
        unit_->current_record = false;
    }
}

// skip_record: the rest of a record whose length is known, which for an
// unformatted sequential one includes the trailing marker.
void TransferState::skip_record(Offset bytes) {
    unit_->bytes_left_subrecord += bytes;
    if (unit_->bytes_left_subrecord == 0) {
        return;
    }
    if (unit_->stream->seek(unit_->bytes_left_subrecord, SEEK_CUR) >= 0) {
        unit_->bytes_left_subrecord = 0;
        return;
    }
    // A stream that cannot seek is read through.
    std::array<char, kSkipChunk> chunk{};
    while (unit_->bytes_left_subrecord > 0) {
        const Offset length = std::min(kSkipChunk, unit_->bytes_left_subrecord);
        const Offset read = unit_->stream->read(chunk.data(), length);
        if (read < 0) {
            status_.raise(IoError::kOs);
            return;
        }
        if (read == 0) {
            // libgfortran would wait here for bytes that never come.
            return;
        }
        unit_->bytes_left_subrecord -= read;
    }
}

// next_record_r: on to the start of the next record.
void TransferState::next_record_r() {
    switch (current_mode()) {
        case FileMode::kUnformattedSequential:
            next_record_r_unf(true);
            unit_->bytes_left = unit_->recl;
            break;
        case FileMode::kFormattedDirect:
        case FileMode::kUnformattedDirect:
            skip_record(unit_->bytes_left);
            break;
        case FileMode::kFormattedStream:
        case FileMode::kFormattedSequential:
            // A field already read the end of the line.
            if (sf_seen_eor_ != 0) {
                sf_seen_eor_ = 0;
                break;
            }
            if (unit_->internal()) {
                const Offset skip =
                    std::min(unit_->bytes_left, unit_->stream->size() - unit_->stream->tell());
                if (unit_->stream->seek(skip, SEEK_CUR) < 0) {
                    status_.raise(IoError::kInternalUnit);
                    break;
                }
                unit_->bytes_left = unit_->recl;
                break;
            }
            for (;;) {
                errno = 0;
                const int c = unit_->fbuf->getc(*unit_->stream);
                if (c == EOF) {
                    if (errno != 0) {
                        status_.raise(IoError::kOs);
                    } else if (stream_io() || modes_.pad == Pad::kNo ||
                               unit_->bytes_left == unit_->recl) {
                        // Nothing of a record was read: the file ended
                        // before it.
                        hit_eof();
                    }
                    break;
                }
                if (stream_io()) {
                    unit_->strm_pos++;
                }
                if (c == '\n') {
                    break;
                }
            }
            break;
        default:
            break;
    }
}

}  // namespace barracuda::fortran::detail
