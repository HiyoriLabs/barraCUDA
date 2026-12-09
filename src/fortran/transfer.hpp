#pragma once

// One data transfer statement, after libgfortran's io/transfer.c: the
// checks that begin it, the walk of its format over the items, the records
// of each access method, and the end of the statement.

#include <cstddef>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <string_view>

#include "fortran/format.hpp"
#include "fortran/io.hpp"
#include "fortran/io_error.hpp"
#include "fortran/io_flags.hpp"
#include "fortran/io_stream.hpp"
#include "fortran/list_read.hpp"
#include "fortran/list_write.hpp"
#include "fortran/read_edit.hpp"
#include "fortran/unit.hpp"
#include "fortran/write_edit.hpp"

namespace barracuda::fortran::detail {

// The specifiers of a data transfer statement.
struct Statement {
    // kReading or kWriting.
    Mode mode = Mode::kWriting;
    // The format, "*" for list-directed transfer, or none for unformatted.
    std::optional<std::string_view> format;
    Handles handles;
    // REC=, or 0 without it.
    int rec = 0;
};

class TransferState final : public Output, public ListInput {
public:
    // st_write and st_read on an external unit.
    TransferState(UnitTable& units, int unit, const Statement& statement);
    // The same on an internal file, which a WRITE fills and a READ reads.
    TransferState(std::span<char> record, const Statement& statement);
    TransferState(std::string_view record, const Statement& statement);
    TransferState(const TransferState&) = delete;
    TransferState(TransferState&&) = delete;
    TransferState& operator=(const TransferState&) = delete;
    TransferState& operator=(TransferState&&) = delete;
    ~TransferState() override = default;

    // wrap_scalar_transfer: one item of the list, ignored after a condition.
    void transfer(const Item& item);
    // st_write_done and st_read_done. Returns the IOSTAT value, again on
    // later calls.
    int finish();
    [[nodiscard]] const std::string& message() const { return status_.message(); }

    char* write_block(std::size_t length) override;
    const char* read_block(std::size_t* length) override;
    void abandon_record() override { next_record(true); }
    void set_read_comma(bool on) override { sf_read_comma_ = on; }
    EditModes& modes() override { return modes_; }
    IoStatus& status() override { return status_; }
    Unit& unit() override { return *unit_; }
    // hit_eof, in transfer_read.cpp.
    void hit_eof() override;
    [[nodiscard]] int item_count() const override { return item_count_; }

private:
    // dtp->u.p.transfer.
    enum class Kind { kNone, kFormatted, kList, kUnformatted };

    void begin(const Statement& statement);
    Unit* get_external_unit(int number, bool formatted);
    void set_internal_unit(std::unique_ptr<MemoryStream> stream, std::size_t length);
    void begin_worker();

    [[nodiscard]] FileMode current_mode() const;
    [[nodiscard]] bool stream_io() const { return unit_->flags.access == Access::kStream; }
    void pre_position();
    void next_record(bool done);
    void next_record_w(bool done);
    void finalize();
    void write_done();

    // The input side, in transfer_read.cpp.
    const char* read_sf(std::size_t* length);
    const char* read_sf_internal(std::size_t* length);
    void see_end_of_line(int c);
    void read_x(std::size_t n);
    void next_record_r();
    void skip_record(Offset bytes);

    // Unformatted transfer, in transfer_unformatted.cpp.
    void unformatted_write(const Item& item);
    void unformatted_read(const Item& item);
    bool write_buf(const char* buffer, Offset nbytes);
    void read_block_direct(char* buffer, Offset nbytes);
    void us_read(bool continued);
    void us_write(bool continued);
    Offset write_us_marker(Offset length);
    void next_record_w_unf(bool next_subrecord);
    void next_record_r_unf(bool complete_record);

    void formatted_write(const Item* item);
    bool write_data(const FormatNode& f, const Item& item);
    bool write_control(const FormatNode& f, Offset bytes_used, bool item_waiting);
    void formatted_read(const Item* item);
    bool read_data(const FormatNode& f, const Item& item);
    bool read_control(const FormatNode& f, Offset bytes_used, bool item_waiting);
    bool require_type(ItemType expected, ItemType actual, const FormatNode* f);
    bool change_mode(const FormatNode& f);
    // The format of a formatted statement.
    FormatCursor& format() { return format_.value(); }
    // The values of a list-directed READ.
    ListReader& list_reader() { return list_reader_.value(); }
    // The items of a list-directed WRITE.
    ListWriter& list_writer() { return list_writer_.value(); }

    IoStatus status_;
    // The table of an external unit, null for an internal file.
    UnitTable* units_ = nullptr;
    Unit* unit_ = nullptr;
    std::unique_ptr<Unit> internal_;
    std::optional<FormatCursor> format_;
    std::optional<ListReader> list_reader_;
    std::optional<ListWriter> list_writer_;
    Kind kind_ = Kind::kNone;
    Mode mode_ = Mode::kWriting;
    bool list_ = false;
    int rec_ = 0;
    EditModes modes_;
    int item_count_ = 0;
    bool seen_dollar_ = false;
    int skips_ = 0;
    int pending_spaces_ = 0;
    Offset max_pos_ = 0;
    bool finished_ = false;
    // The end of the record a read met: 1 for a newline or a lone carriage
    // return, 2 for both.
    int sf_seen_eor_ = 0;
    bool eor_condition_ = false;
    bool at_eof_ = false;
    // A comma ends a numeric field early.
    bool sf_read_comma_ = true;
};

}  // namespace barracuda::fortran::detail
