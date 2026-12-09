// The statements of io.hpp, each made of the libgfortran entry points the
// detail layer ports: st_write, transfer_* and st_write_done for a WRITE.

#include "fortran/io.hpp"

#include <cstdint>
#include <memory>
#include <optional>
#include <utility>

#include "fortran/file_statements.hpp"
#include "fortran/transfer.hpp"
#include "fortran/unit.hpp"
#include "fortran/write_edit.hpp"

namespace barracuda::fortran {

namespace {

using detail::Item;
using detail::ItemType;

template <typename T>
Item scalar_item(ItemType type, const T& value) {
    return Item{.type = type,
                .kind = static_cast<int>(sizeof(T)),
                .size = sizeof(T),
                .source = reinterpret_cast<const char*>(&value),
                .target = nullptr};
}

template <typename T>
Item target_item(ItemType type, T& target) {
    return Item{.type = type,
                .kind = static_cast<int>(sizeof(T)),
                .size = sizeof(T),
                .source = reinterpret_cast<const char*>(&target),
                .target = reinterpret_cast<char*>(&target)};
}

// transfer_character gives a zero-length item a pointer, because a null
// one means that no item is left.
constexpr char kEmptyString[1] = {};

// A statement without a format is an unformatted one.
detail::Statement statement(detail::Mode mode, std::optional<std::string_view> format,
                            Handles handles, int rec = 0) {
    return detail::Statement{.mode = mode, .format = format, .handles = handles, .rec = rec};
}

}  // namespace

Transfer::Transfer(std::unique_ptr<detail::TransferState> state) : state_(state.release()) {}

void Transfer::end() {
    if (state_ != nullptr) {
        (void)state_->finish();
        delete state_;
        state_ = nullptr;
    }
}

void Transfer::put(int value) {
    const auto integer = static_cast<std::int32_t>(value);
    state_->transfer(scalar_item(ItemType::kInteger, integer));
}

void Transfer::put(float value) {
    state_->transfer(scalar_item(ItemType::kReal, value));
}

void Transfer::put(double value) {
    state_->transfer(scalar_item(ItemType::kReal, value));
}

void Transfer::put(bool value) {
    // LOGICAL(4): 1 for .TRUE., as gfortran stores it.
    const std::int32_t logical = value ? 1 : 0;
    state_->transfer(scalar_item(ItemType::kLogical, logical));
}

void Transfer::put(std::int8_t value) {
    state_->transfer(scalar_item(ItemType::kInteger, value));
}

void Transfer::put(std::string_view value) {
    state_->transfer(Item{.type = ItemType::kCharacter,
                          .kind = 1,
                          .size = value.size(),
                          .source = value.data() != nullptr ? value.data() : kEmptyString,
                          .target = nullptr});
}

Transfer& Transfer::operator>>(int& target) {
    auto integer = static_cast<std::int32_t>(target);
    state_->transfer(target_item(ItemType::kInteger, integer));
    target = integer;
    return *this;
}

Transfer& Transfer::operator>>(float& target) {
    state_->transfer(target_item(ItemType::kReal, target));
    return *this;
}

Transfer& Transfer::operator>>(double& target) {
    state_->transfer(target_item(ItemType::kReal, target));
    return *this;
}

Transfer& Transfer::operator>>(bool& target) {
    // A LOGICAL(4) that a failed read leaves as it was.
    std::int32_t logical = target ? 1 : 0;
    state_->transfer(target_item(ItemType::kLogical, logical));
    target = logical != 0;
    return *this;
}

Transfer& Transfer::operator>>(std::span<char> target) {
    char empty = ' ';
    char* data = target.data() != nullptr ? target.data() : &empty;
    state_->transfer(Item{.type = ItemType::kCharacter,
                          .kind = 1,
                          .size = target.size(),
                          .source = data,
                          .target = data});
    return *this;
}

int Transfer::finish() {
    return state_->finish();
}

std::string_view Transfer::iomsg() const {
    return state_->message();
}

Io::Io() : units_(std::make_unique<detail::UnitTable>()) {}
Io::~Io() = default;

int Io::open(const OpenSpec& spec) {
    detail::IoStatus status(spec.handles, units_.get());
    detail::open_unit(*units_, spec, status);
    return status.iostat();
}

int Io::close(int unit, std::string_view status, Handles handles) {
    detail::IoStatus outcome(handles, units_.get());
    detail::close_unit(*units_, unit, status, outcome);
    return outcome.iostat();
}

int Io::rewind(int unit, Handles handles) {
    detail::IoStatus status(handles, units_.get());
    detail::rewind_unit(*units_, unit, status);
    return status.iostat();
}

int Io::backspace(int unit, Handles handles) {
    detail::IoStatus status(handles, units_.get());
    detail::backspace_unit(*units_, unit, status);
    return status.iostat();
}

int Io::flush(int unit, Handles handles) {
    detail::IoStatus status(handles, units_.get());
    detail::flush_unit(*units_, unit, status);
    return status.iostat();
}

void Io::flush_all() {
    units_->flush_all();
}

Inquiry Io::inquire_unit(int unit) const {
    return detail::inquire_unit(*units_, unit);
}

Inquiry Io::inquire_file(std::string_view file) const {
    return detail::inquire_file(*units_, file);
}

Transfer Io::start_write(int unit, std::string_view format, Handles handles, int rec) {
    return Transfer(std::make_unique<detail::TransferState>(
        *units_, unit, statement(detail::Mode::kWriting, format, handles, rec)));
}
Transfer Io::read(int unit, std::string_view format, Handles handles, int rec) {
    return Transfer(std::make_unique<detail::TransferState>(
        *units_, unit, statement(detail::Mode::kReading, format, handles, rec)));
}
Transfer Io::write_unformatted(int unit, Handles handles, int rec) {
    return Transfer(std::make_unique<detail::TransferState>(
        *units_, unit, statement(detail::Mode::kWriting, std::nullopt, handles, rec)));
}
Transfer Io::read_unformatted(int unit, Handles handles, int rec) {
    return Transfer(std::make_unique<detail::TransferState>(
        *units_, unit, statement(detail::Mode::kReading, std::nullopt, handles, rec)));
}

Transfer write_internal(std::span<char> record, std::string_view format, Handles handles) {
    return Transfer(std::make_unique<detail::TransferState>(
        record, statement(detail::Mode::kWriting, format, handles)));
}
Transfer read_internal(std::string_view record, std::string_view format, Handles handles) {
    return Transfer(std::make_unique<detail::TransferState>(
        record, statement(detail::Mode::kReading, format, handles)));
}

}  // namespace barracuda::fortran
