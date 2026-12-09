// The walk of a format over the items of a formatted statement, after
// libgfortran's formatted_transfer_scalar_write in io/transfer.c.

#include <algorithm>
#include <cstdio>
#include <string>

#include "fortran/transfer.hpp"

namespace barracuda::fortran::detail {

bool TransferState::require_type(ItemType expected, ItemType actual, const FormatNode* f) {
    if (actual == expected) {
        return false;
    }
    std::string message = "Expected ";
    message += type_name(expected);
    message += " for item " + std::to_string(item_count_ - 1) + " in formatted transfer, got ";
    message += type_name(actual);
    format().error(status_, f, message);
    return true;
}

// The descriptors that set a mode of the statement. Returns false for any
// other.
bool TransferState::change_mode(const FormatNode& f) {
    switch (f.format) {
        case Token::kS:
            modes_.sign = Sign::kProcDefined;
            break;
        case Token::kSs:
            modes_.sign = Sign::kSuppress;
            break;
        case Token::kSp:
            modes_.sign = Sign::kPlus;
            break;
        case Token::kBn:
            modes_.blank = Blank::kNull;
            break;
        case Token::kBz:
            modes_.blank = Blank::kZero;
            break;
        case Token::kDc:
            modes_.decimal = Decimal::kComma;
            break;
        case Token::kDp:
            modes_.decimal = Decimal::kPoint;
            break;
        case Token::kRc:
            modes_.round = Round::kCompatible;
            break;
        case Token::kRd:
            modes_.round = Round::kDown;
            break;
        case Token::kRn:
            modes_.round = Round::kNearest;
            break;
        case Token::kRp:
            modes_.round = Round::kProcDefined;
            break;
        case Token::kRu:
            modes_.round = Round::kUp;
            break;
        case Token::kRz:
            modes_.round = Round::kZero;
            break;
        case Token::kP:
            modes_.scale_factor = f.w;
            break;
        case Token::kDollar:
            seen_dollar_ = true;
            break;
        default:
            return false;
    }
    return true;
}

// Edits the item with a data descriptor. Returns false when the statement
// stops on an error.
bool TransferState::write_data(const FormatNode& f, const Item& item) {
    switch (f.format) {
        case Token::kI:
            if (require_type(ItemType::kInteger, item.type, &f)) {
                return false;
            }
            write_i(*this, f, item.source, item.kind);
            break;
        case Token::kB:
            write_b(*this, f, item.source, item.kind);
            break;
        case Token::kO:
            write_o(*this, f, item.source, item.kind);
            break;
        case Token::kZ:
            write_z(*this, f, item.source, item.kind);
            break;
        case Token::kA:
            write_a(*this, f, item.source, item.size);
            break;
        case Token::kL:
            write_l(*this, f, item.source, item.kind);
            break;
        case Token::kD:
        case Token::kE:
        case Token::kEn:
        case Token::kEs:
            if (require_type(ItemType::kReal, item.type, &f)) {
                return false;
            }
            if (f.w == 0) {
                write_real_w0(*this, f, item.source, item.kind);
            } else {
                write_float(*this, f, item.source, item.kind);
            }
            break;
        case Token::kF:
            if (require_type(ItemType::kReal, item.type, &f)) {
                return false;
            }
            write_float(*this, f, item.source, item.kind);
            break;
        case Token::kG:
            switch (item.type) {
                case ItemType::kInteger:
                    write_i(*this, f, item.source, item.kind);
                    break;
                case ItemType::kLogical:
                    write_l(*this, f, item.source, item.kind);
                    break;
                case ItemType::kCharacter:
                    write_a(*this, f, item.source, item.size);
                    break;
                case ItemType::kReal:
                    if (f.w == 0) {
                        write_real_w0(*this, f, item.source, item.kind);
                    } else {
                        write_float(*this, f, item.source, item.kind);
                    }
                    break;
            }
            break;
        case Token::kDt:
            format().error(status_, &f,
                           "Missing DTIO procedure or intrinsic type passed for item " +
                               std::to_string(item_count_ - 1) + " in formatted transfer");
            return false;
        default:
            break;
    }
    return true;
}

// Carries out a descriptor that edits no item. Returns false when the
// format stops.
bool TransferState::write_control(const FormatNode& f, Offset bytes_used, bool item_waiting) {
    switch (f.format) {
        case Token::kString:
            write_constant_string(*this, f, format().text());
            break;
        case Token::kX:
        case Token::kTr: {
            skips_ += f.w;
            const Offset pos = bytes_used + skips_ - 1;
            pending_spaces_ = static_cast<int>(pos - max_pos_ + 1);
            break;
        }
        case Token::kTl:
        case Token::kT: {
            Offset pos = 0;
            if (f.format == Token::kTl) {
                // Nothing written yet: the tab cannot go below zero.
                if (bytes_used == 0) {
                    pending_spaces_ -= f.w;
                    skips_ -= f.w;
                    skips_ = std::max(skips_, 0);
                }
                pos = bytes_used - f.w;
            } else {
                pos = f.w - pending_spaces_ - 1;
            }
            // Tabbing left past the start of the record stops there.
            pos = std::max<Offset>(pos, 0);
            skips_ = static_cast<int>(skips_ + pos - bytes_used);
            pending_spaces_ =
                static_cast<int>(std::max<Offset>(pending_spaces_ + pos - max_pos_, 0));
            break;
        }
        case Token::kSlash:
            skips_ = 0;
            pending_spaces_ = 0;
            next_record(false);
            break;
        case Token::kColon:
            // Stops the format unless another item is waiting.
            if (!item_waiting) {
                return false;
            }
            break;
        default:
            (void)change_mode(f);
            break;
    }
    return true;
}

// formatted_transfer_scalar_write: edits the item, or with none, the
// descriptors before the next data descriptor.
void TransferState::formatted_write(const Item* item) {
    int n = item != nullptr ? 1 : 0;
    for (;;) {
        // After reversion, another item starts a new record.
        if (format().reversion_flag && n > 0) {
            format().reversion_flag = false;
            next_record(false);
        }
        if (!status_.ok()) {
            break;
        }
        const FormatNode* f = format().next(status_);
        if (f == nullptr) {
            if (n > 0) {
                status_.raise(IoError::kFormat,
                              "Insufficient data descriptors in format after reversion");
            }
            return;
        }
        // X, TR and T movements to the right are made only before a field,
        // so that a record never ends in their blanks.
        const Token t = f->format;
        if (skips_ != 0 && ((n > 0 && is_data_descriptor(t)) || t == Token::kString)) {
            if (skips_ > 0) {
                write_x(*this, skips_, pending_spaces_);
                max_pos_ = std::max(max_pos_, unit_->recl - unit_->bytes_left);
            }
            if (skips_ < 0) {
                if (unit_->internal()) {
                    (void)unit_->stream->seek(skips_, SEEK_CUR);
                } else {
                    (void)fbuf_seek(*unit_, skips_, SEEK_CUR);
                }
                unit_->bytes_left -= skips_;
            }
            skips_ = 0;
            pending_spaces_ = 0;
        }
        const Offset bytes_used =
            stream_io() ? static_cast<Offset>(unit_->fbuf->act()) : unit_->recl - unit_->bytes_left;
        if (is_data_descriptor(t)) {
            // The data descriptor waits for the next item.
            if (n == 0 || item == nullptr) {
                format().unget(f);
                return;
            }
            if (!write_data(*f, *item)) {
                return;
            }
            n--;
        } else if (!write_control(*f, bytes_used, n > 0)) {
            return;
        }
        const Offset pos =
            stream_io() ? static_cast<Offset>(unit_->fbuf->act()) : unit_->recl - unit_->bytes_left;
        max_pos_ = std::max(max_pos_, pos);
    }
}

// Reads the item with a data descriptor. Returns false when the statement
// stops on an error.
bool TransferState::read_data(const FormatNode& f, const Item& item) {
    switch (f.format) {
        case Token::kI:
            if (require_type(ItemType::kInteger, item.type, &f)) {
                return false;
            }
            read_decimal(*this, f, item.target, item.kind);
            break;
        case Token::kB:
            read_radix(*this, f, item.target, item.kind, 2);
            break;
        case Token::kO:
            read_radix(*this, f, item.target, item.kind, 8);
            break;
        case Token::kZ:
            read_radix(*this, f, item.target, item.kind, 16);
            break;
        case Token::kA:
            read_a(*this, f, item.target, item.size);
            break;
        case Token::kL:
            read_l(*this, f, item.target, item.kind);
            break;
        case Token::kD:
        case Token::kE:
        case Token::kEn:
        case Token::kEs:
        case Token::kF:
            if (require_type(ItemType::kReal, item.type, &f)) {
                return false;
            }
            read_f(*this, f, item.target, item.kind);
            break;
        case Token::kG:
            switch (item.type) {
                case ItemType::kInteger:
                    read_decimal(*this, f, item.target, item.kind);
                    break;
                case ItemType::kLogical:
                    read_l(*this, f, item.target, item.kind);
                    break;
                case ItemType::kCharacter:
                    read_a(*this, f, item.target, item.size);
                    break;
                case ItemType::kReal:
                    read_f(*this, f, item.target, item.kind);
                    break;
            }
            break;
        case Token::kDt:
            format().error(status_, &f,
                           "Missing DTIO procedure or intrinsic type passed for item " +
                               std::to_string(item_count_ - 1) + " in formatted transfer");
            return false;
        default:
            break;
    }
    return true;
}

// Carries out a descriptor that edits no item. Returns false when the
// format stops.
bool TransferState::read_control(const FormatNode& f, Offset bytes_used, bool item_waiting) {
    switch (f.format) {
        case Token::kString:
            format().error(status_, &f, "Constant string in input format");
            return false;
        case Token::kX:
        case Token::kTr: {
            skips_ += f.w;
            const Offset pos = bytes_used + skips_ - 1;
            pending_spaces_ = static_cast<int>(pos - max_pos_ + 1);
            read_x(static_cast<std::size_t>(f.w));
            break;
        }
        case Token::kTl:
        case Token::kT: {
            Offset pos = 0;
            if (f.format == Token::kTl) {
                // Nothing read yet: the tab cannot go below zero.
                if (bytes_used == 0) {
                    pending_spaces_ -= f.w;
                    skips_ -= f.w;
                    skips_ = std::max(skips_, 0);
                }
                pos = bytes_used - f.w;
            } else {
                pos = f.w - 1;
            }
            // Tabbing left past the start of the record stops there.
            pos = std::max<Offset>(pos, 0);
            skips_ = static_cast<int>(skips_ + pos - bytes_used);
            pending_spaces_ =
                static_cast<int>(std::max<Offset>(pending_spaces_ + pos - max_pos_, 0));
            if (skips_ == 0) {
                break;
            }
            // The line end a field met is behind the position.
            if (sf_seen_eor_ != 0 && !unit_->internal()) {
                unit_->bytes_left -= sf_seen_eor_;
                skips_ -= sf_seen_eor_;
                if (pending_spaces_ == 0) {
                    sf_seen_eor_ = 0;
                }
            }
            if (skips_ < 0) {
                if (unit_->internal()) {
                    (void)unit_->stream->seek(skips_, SEEK_CUR);
                } else {
                    (void)fbuf_seek(*unit_, skips_, SEEK_CUR);
                }
                unit_->bytes_left -= skips_;
                skips_ = 0;
                pending_spaces_ = 0;
            } else {
                read_x(static_cast<std::size_t>(skips_));
            }
            break;
        }
        case Token::kSlash:
            skips_ = 0;
            pending_spaces_ = 0;
            next_record(false);
            break;
        case Token::kColon:
            // Stops the format unless another item is waiting.
            if (!item_waiting) {
                return false;
            }
            break;
        default:
            (void)change_mode(f);
            break;
    }
    return true;
}

// formatted_transfer_scalar_read: reads the item, or with none, goes
// through the descriptors before the next data descriptor.
void TransferState::formatted_read(const Item* item) {
    int n = item != nullptr ? 1 : 0;
    // After an end of record that ends the statement, nothing is read.
    if (eor_condition_) {
        return;
    }
    sf_read_comma_ = modes_.decimal != Decimal::kComma;
    for (;;) {
        // After reversion, another item starts a new record.
        if (format().reversion_flag && n > 0) {
            format().reversion_flag = false;
            next_record(false);
        }
        if (!status_.ok()) {
            break;
        }
        const FormatNode* f = format().next(status_);
        if (f == nullptr) {
            if (n > 0) {
                status_.raise(IoError::kFormat,
                              "Insufficient data descriptors in format after reversion");
            }
            return;
        }
        const Token t = f->format;
        const Offset bytes_used = stream_io() ? 0 : unit_->recl - unit_->bytes_left;
        if (is_data_descriptor(t)) {
            // The data descriptor waits for the next item.
            if (n == 0 || item == nullptr) {
                format().unget(f);
                return;
            }
            if (!read_data(*f, *item)) {
                return;
            }
            n--;
        } else if (!read_control(*f, bytes_used, n > 0)) {
            return;
        }
        skips_ = 0;
        max_pos_ = std::max(max_pos_, unit_->recl - unit_->bytes_left);
    }
}

}  // namespace barracuda::fortran::detail
