#pragma once

// The units of a program, after libgfortran's io/unit.c and the connection
// half of io/open.c: the table of units, with 0, 5 and 6 preconnected to the
// standard streams, and the connection of a unit to a file.

#include <sys/types.h>

#include <cstddef>
#include <map>
#include <memory>
#include <optional>
#include <string>
#include <string_view>

#include "fortran/format.hpp"
#include "fortran/format_buffer.hpp"
#include "fortran/io_error.hpp"
#include "fortran/io_flags.hpp"
#include "fortran/io_stream.hpp"

namespace barracuda::fortran::detail {

inline constexpr Offset kMaxOffset = 0x7FFFFFFFFFFFFFFF;
// default_recl: the record length of a unit connected without RECL=. Bit 31
// is clear so that a 4-byte RECL= in INQUIRE reads HUGE(0) rather than -1.
inline constexpr Offset kDefaultRecl = kMaxOffset & ~(Offset{1} << 31);
// GFC_MAX_SUBRECORD_LENGTH: 2**31 - 9.
inline constexpr Offset kMaxSubrecordLength = 2147483639;

inline constexpr int kStdinUnit = 5;
inline constexpr int kStdoutUnit = 6;
inline constexpr int kStderrUnit = 0;

// gfc_unit: a connection, its position and the record in progress.
struct Unit {
    int number = 0;
    std::unique_ptr<Stream> stream;
    // The stream of an internal unit, which transfers through its memory.
    MemoryStream* memory = nullptr;
    UnitFlags flags;
    std::string filename;
    std::unique_ptr<FormatBuffer> fbuf;
    FormatCache formats;
    // The identity of the file when it was connected, as fd_to_stream
    // records it for INQUIRE by file.
    dev_t device = static_cast<dev_t>(-1);
    ino_t inode = static_cast<ino_t>(-1);

    Mode mode = Mode::kReading;
    Endfile endfile = Endfile::kNo;
    bool read_bad = false;
    bool current_record = false;
    // An unformatted sequential record continues in another subrecord.
    bool continued = false;
    Offset recl = 0;
    Offset recl_subrecord = 0;
    Offset maxrec = 0;
    Offset last_record = 0;
    Offset bytes_left = 0;
    Offset bytes_left_subrecord = 0;
    Offset strm_pos = 0;
    // The character list-directed input read ahead, or EOF - 1 for none.
    int last_char = 0;

    [[nodiscard]] bool internal() const { return memory != nullptr; }
};

// The fbuf_* calls, which do nothing on a unit without a format buffer.
inline std::ptrdiff_t fbuf_reset(Unit& unit) {
    return unit.fbuf ? unit.fbuf->reset(*unit.stream, unit.mode) : 0;
}
inline int fbuf_flush(Unit& unit, Mode mode) {
    return unit.fbuf ? unit.fbuf->flush(*unit.stream, mode) : 0;
}
inline std::ptrdiff_t fbuf_seek(Unit& unit, std::ptrdiff_t offset, int whence) {
    return unit.fbuf ? unit.fbuf->seek(offset, whence) : -1;
}
inline int fbuf_flush_list(Unit& unit, Mode mode) {
    return unit.fbuf ? unit.fbuf->flush_list(*unit.stream, mode) : 0;
}

// The specifiers of OPEN that new_unit acts on besides the flags.
struct Connection {
    std::optional<std::string_view> file;
    std::optional<Offset> recl;
};

class UnitTable {
public:
    UnitTable();
    UnitTable(const UnitTable&) = delete;
    UnitTable(UnitTable&&) = delete;
    UnitTable& operator=(const UnitTable&) = delete;
    UnitTable& operator=(UnitTable&&) = delete;
    ~UnitTable() { close_all(); }

    // find_unit: the unit, connected or not, or null.
    Unit* find(int number);
    [[nodiscard]] const Unit* find(int number) const;
    // find_or_create_unit: an unconnected unit is made when none exists.
    Unit& find_or_create(int number);
    // find_file: a connected unit whose file is path, or null.
    [[nodiscard]] const Unit* find_file(const std::string& path) const;

    // new_unit: connects the unit, completing flags with the defaults. On
    // failure the error is raised, the unit removed and null returned.
    Unit* connect(Unit& unit, UnitFlags& flags, const Connection& spec, IoStatus& status);
    // close_unit: closes the stream and removes the unit. Returns nonzero
    // when closing failed.
    int close(Unit& unit);
    // close_units: what the end of the program does to every unit.
    void close_all();
    // flush_all_units: flushes the stream of every unit, but not the
    // record buffers.
    void flush_all();

private:
    void preconnect(int number, int fd, Action action, Endfile endfile, std::size_t buffer,
                    std::string_view name);

    std::map<int, std::unique_ptr<Unit>> units_;
};

// test_endfile: a unit connected at the end of its file is at its endfile.
void test_endfile(Unit& unit);

// unit_truncate: ends the file at pos, after the record buffer. Returns
// nonzero after raising the error.
int unit_truncate(Unit& unit, Offset pos, IoStatus& status);

// The path of FILE= as libgfortran uses it: up to the first NUL, with
// trailing blanks removed.
std::string file_path(std::string_view file);

}  // namespace barracuda::fortran::detail
