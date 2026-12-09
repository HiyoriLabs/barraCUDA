// The unformatted side of a data transfer statement, after libgfortran's
// io/transfer.c: the bytes of the items as they are in memory, the
// records of direct access, and the record markers of sequential access,
// which split a record longer than a subrecord into several.

#include <algorithm>
#include <array>
#include <bit>
#include <cstdint>
#include <cstdio>

#include "fortran/transfer.hpp"

namespace barracuda::fortran::detail {

namespace {

// A record marker is a native 4-byte integer, since no program here sets
// compile_options.record_marker or a CONVERT= other than native.
using Marker = std::array<char, sizeof(std::int32_t)>;
constexpr Offset kMarkerLength = sizeof(std::int32_t);

}  // namespace

// unformatted_write: write_buf of the item's bytes.
void TransferState::unformatted_write(const Item& item) {
    (void)write_buf(item.source, static_cast<Offset>(item.size));
}

// unformatted_read: read_block_direct into the item.
void TransferState::unformatted_read(const Item& item) {
    read_block_direct(item.target, static_cast<Offset>(item.size));
}

// write_buf. A sequential record continues in a new subrecord when the
// current one is full, and a direct access record never grows.
bool TransferState::write_buf(const char* buffer, Offset nbytes) {
    Stream& stream = *unit_->stream;
    if (stream_io()) {
        const Offset written = stream.write(buffer, nbytes);
        if (written < 0) {
            status_.raise(IoError::kOs);
            return false;
        }
        unit_->strm_pos += written;
        return true;
    }
    if (unit_->flags.access == Access::kDirect) {
        if (unit_->bytes_left < nbytes) {
            status_.raise(IoError::kDirectEor);
            return false;
        }
        const Offset written = stream.write(buffer, nbytes);
        if (written < 0) {
            status_.raise(IoError::kOs);
            return false;
        }
        unit_->strm_pos += written;
        unit_->bytes_left -= written;
        return true;
    }
    bool short_record = false;
    if (unit_->flags.has_recl && nbytes > unit_->bytes_left) {
        nbytes = unit_->bytes_left;
        short_record = true;
    }
    Offset have_written = 0;
    for (;;) {
        Offset to_write = std::min(unit_->bytes_left_subrecord, nbytes);
        unit_->bytes_left_subrecord -= to_write;
        to_write = stream.write(buffer + have_written, to_write);
        if (to_write < 0) {
            status_.raise(IoError::kOs);
            return false;
        }
        unit_->strm_pos += to_write;
        nbytes -= to_write;
        have_written += to_write;
        if (nbytes == 0) {
            break;
        }
        next_record_w_unf(true);
        us_write(true);
    }
    unit_->bytes_left -= have_written;
    if (short_record) {
        status_.raise(IoError::kShortRecord);
        return false;
    }
    return true;
}

// read_block_direct. A sequential record that ends before the item is an
// error unless it continues in another subrecord, while a direct access
// record past the end of the file reads short without one.
void TransferState::read_block_direct(char* buffer, Offset nbytes) {
    Stream& stream = *unit_->stream;
    if (stream_io()) {
        const Offset have_read = stream.read(buffer, nbytes);
        if (have_read < 0) {
            status_.raise(IoError::kOs);
            return;
        }
        unit_->strm_pos += have_read;
        if (have_read != nbytes) {
            hit_eof();
        }
        return;
    }
    if (unit_->flags.access == Access::kDirect) {
        const bool short_record = unit_->bytes_left < nbytes;
        if (short_record) {
            nbytes = unit_->bytes_left;
        }
        unit_->bytes_left -= nbytes;
        const Offset have_read = stream.read(buffer, nbytes);
        if (have_read < 0) {
            status_.raise(IoError::kOs);
            return;
        }
        if (have_read == nbytes && short_record) {
            status_.raise(IoError::kShortRecord);
        }
        return;
    }
    Offset to_read_record = nbytes;
    bool short_record = false;
    if (unit_->flags.has_recl && nbytes > unit_->bytes_left) {
        to_read_record = unit_->bytes_left;
        short_record = true;
    }
    Offset have_read_record = 0;
    for (;;) {
        const Offset to_read_subrecord = std::min(unit_->bytes_left_subrecord, to_read_record);
        to_read_record -= to_read_subrecord;
        unit_->bytes_left_subrecord -= to_read_subrecord;
        const Offset have_read = stream.read(buffer + have_read_record, to_read_subrecord);
        if (have_read < 0) {
            status_.raise(IoError::kOs);
            return;
        }
        have_read_record += have_read;
        if (have_read != to_read_subrecord) {
            // The trailing marker would still be there.
            status_.raise(IoError::kCorruptFile);
            return;
        }
        if (to_read_record == 0) {
            break;
        }
        if (!unit_->continued) {
            // The next READ starts at the next record.
            unit_->current_record = false;
            next_record_r_unf(false);
            status_.raise(IoError::kShortRecord);
            return;
        }
        next_record_r_unf(false);
        us_read(true);
        if (!status_.ok()) {
            // libgfortran would go on reading past the end of the file.
            return;
        }
    }
    unit_->bytes_left -= have_read_record;
    if (short_record) {
        status_.raise(IoError::kShortRecord);
    }
}

// us_read: the marker that starts a record or one of its subrecords. A
// negative length means that more subrecords follow.
void TransferState::us_read(bool continued) {
    Marker marker{};
    const Offset nr = unit_->stream->read(marker.data(), kMarkerLength);
    if (nr == 0) {
        hit_eof();
        return;
    }
    if (nr != kMarkerLength) {
        status_.raise(IoError::kBadUs);
        return;
    }
    const Offset length = std::bit_cast<std::int32_t>(marker);
    unit_->continued = length < 0;
    unit_->bytes_left_subrecord = unit_->continued ? -length : length;
    if (!continued) {
        unit_->bytes_left = unit_->recl;
    }
}

// us_write: a placeholder for the marker that next_record_w_unf fills in.
void TransferState::us_write(bool continued) {
    constexpr Marker kPlaceholder{};
    if (unit_->stream->write(kPlaceholder.data(), kMarkerLength) != kMarkerLength) {
        status_.raise(IoError::kOs);
    }
    unit_->bytes_left_subrecord = unit_->recl_subrecord;
    unit_->continued = continued;
}

// write_us_marker.
Offset TransferState::write_us_marker(Offset length) {
    const auto marker = std::bit_cast<Marker>(static_cast<std::int32_t>(length));
    return unit_->stream->write(marker.data(), kMarkerLength);
}

// next_record_w_unf: the length of the subrecord just written, in the
// marker before it and in one after it. The leading marker is negative
// when another subrecord follows, the trailing one when one came before.
void TransferState::next_record_w_unf(bool next_subrecord) {
    const Offset m = unit_->recl_subrecord - unit_->bytes_left_subrecord;
    Stream& stream = *unit_->stream;
    if (stream.seek(-m - kMarkerLength, SEEK_CUR) < 0 ||
        write_us_marker(next_subrecord ? -m : m) < 0 || stream.seek(m, SEEK_CUR) < 0 ||
        write_us_marker(unit_->continued ? -m : m) < 0) {
        status_.raise(IoError::kOs);
    }
}

// next_record_r_unf: past the trailing marker, and with complete_record
// past the subrecords that continue the record.
void TransferState::next_record_r_unf(bool complete_record) {
    for (;;) {
        skip_record(kMarkerLength);
        if (!complete_record || !unit_->continued) {
            return;
        }
        us_read(true);
        if (!status_.ok()) {
            // libgfortran would go on reading past the end of the file.
            return;
        }
    }
}

}  // namespace barracuda::fortran::detail
