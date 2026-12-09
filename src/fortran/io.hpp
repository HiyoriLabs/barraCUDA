#pragma once

// Fortran I/O with gfortran's results, byte for byte: the unit table, OPEN,
// CLOSE, INQUIRE and file positioning, and formatted, list-directed and
// unformatted data transfer on external and internal files.
//
// A data transfer statement becomes a Transfer, which takes the I/O list one
// item at a time, so an implied DO becomes a loop:
//
//         WRITE (PRTEST, 6020) KCGRD(1), ETOT, HM
//    6020 FORMAT (' SSURF: POINT', I6, 2E12.4)
//
//     io.write(m.ocpcomm4.prtest, "(' SSURF: POINT', I6, 2E12.4)")
//         << kcgrd(1) << etot << hm;
//
//         READ (NDS, '(A)', END=90, IOSTAT=IOSTAT) LINE
//
//     auto read = io.read(nds, "(A)", fortran::kIostat);
//     read >> line;
//     iostat = read.finish();
//
// The format is the text of the FORMAT statement or character expression,
// parentheses included, or "*" for list-directed transfer. The statement
// ends when finish() returns its IOSTAT value, or when the Transfer is
// destroyed. A condition the statement does not handle ends the program
// with gfortran's message and exit status.
//
// Code that both backends run (BARRACUDA_HD) writes through Io too, but only
// on the host: a device run never reaches an I/O statement, and stops if it
// does. The CUDA backend's diagnostic image records the statement instead,
// for the host to replay (device_records.hpp). Such code passes formats and
// text as C strings: device code must never make a std::string_view of one,
// as nvcc compiles the strlen that takes as unreachable, silently dropping
// the code that leads to it.

#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>
#include <string>
#include <string_view>

#include "fortran/character.hpp"
#include "fortran/device_records.hpp"
#include "mathlib/hd.hpp"

// The body of a write that code on both backends may contain: host on the
// host, record in the CUDA backend's diagnostic image, and a stop on another
// device.
#if defined(__CUDA_ARCH__) && defined(BARRACUDA_DEVICE_DIAGNOSTICS)
#define BARRACUDA_HOST_IO(host, record) record
#elif defined(__CUDA_ARCH__)
#define BARRACUDA_HOST_IO(host, record) __trap()
#else
#define BARRACUDA_HOST_IO(host, record) host
#endif

namespace barracuda::fortran {

// IOSTAT values at end of file and end of record, as gfortran sets them.
inline constexpr int kIostatEnd = -1;
inline constexpr int kIostatEor = -2;

// The conditions a statement handles: END=, EOR= and ERR=. IOSTAT= handles
// all three.
struct Handles {
    bool end = false;
    bool eor = false;
    bool error = false;
};
inline constexpr Handles kIostat{.end = true, .eor = true, .error = true};

namespace detail {
class TransferState;
class UnitTable;
}  // namespace detail

class Transfer {
public:
    BARRACUDA_HD Transfer(Transfer&& other) noexcept : state_(other.state_) {
        other.state_ = nullptr;
    }
    Transfer(const Transfer&) = delete;
    Transfer& operator=(const Transfer&) = delete;
    Transfer& operator=(Transfer&&) = delete;
    BARRACUDA_HD ~Transfer() {
#if defined(__CUDA_ARCH__) && defined(BARRACUDA_DEVICE_DIAGNOSTICS)
        if (state_ != nullptr) {
            records::end();
        }
#elif !defined(__CUDA_ARCH__)
        end();
#endif
    }

    // Output list items.
    BARRACUDA_HD Transfer& operator<<(int value) {
        BARRACUDA_HOST_IO(put(value), records::item(value));
        return *this;
    }
    BARRACUDA_HD Transfer& operator<<(float value) {
        BARRACUDA_HOST_IO(put(value), records::item(value));
        return *this;
    }
    BARRACUDA_HD Transfer& operator<<(double value) {
        BARRACUDA_HOST_IO(put(value), records::item(value));
        return *this;
    }
    BARRACUDA_HD Transfer& operator<<(bool value) {
        BARRACUDA_HOST_IO(put(value), records::item(value));
        return *this;
    }
    // An INTEGER(1).
    BARRACUDA_HD Transfer& operator<<(std::int8_t value) {
        BARRACUDA_HOST_IO(put(value), records::item(value));
        return *this;
    }
    BARRACUDA_HD Transfer& operator<<(std::string_view value) {
        BARRACUDA_HOST_IO(put(value), records::item(value.data(), value.size()));
        return *this;
    }
    BARRACUDA_HD Transfer& operator<<(const char* value) {
        BARRACUDA_HOST_IO(put(std::string_view(value)),
                          records::item(value, records::length(value)));
        return *this;
    }
    template <std::size_t N>
    BARRACUDA_HD Transfer& operator<<(const Character<N>& value) {
        BARRACUDA_HOST_IO(put(value.view()), records::item(value.view().data(), N));
        return *this;
    }

    // Input list items.
    Transfer& operator>>(int& target);
    Transfer& operator>>(float& target);
    Transfer& operator>>(double& target);
    Transfer& operator>>(bool& target);
    Transfer& operator>>(std::span<char> target);
    template <std::size_t N>
    Transfer& operator>>(Character<N>& target) {
        return *this >> target.span();
    }

    // Ends the statement and returns its IOSTAT value. Later calls return
    // it again.
    int finish();
    // IOMSG: the message of the condition that ended the statement.
    [[nodiscard]] std::string_view iomsg() const;

private:
    friend class Io;
    friend Transfer write_internal(std::span<char> record, std::string_view format,
                                   Handles handles);
    friend Transfer read_internal(std::string_view record, std::string_view format,
                                  Handles handles);
    explicit Transfer(std::unique_ptr<detail::TransferState> state);
    BARRACUDA_HD explicit Transfer(detail::TransferState* state) : state_(state) {}

    void put(int value);
    void put(float value);
    void put(double value);
    void put(bool value);
    void put(std::int8_t value);
    void put(std::string_view value);
    // Ends the statement, if it has not ended, and frees its state.
    void end();

    detail::TransferState* state_ = nullptr;
};

// The specifiers of an OPEN statement. An empty string is an omitted one.
struct OpenSpec {
    int unit = 0;
    std::string_view file{};
    std::string_view status{};
    std::string_view form{};
    std::string_view access{};
    std::string_view action{};
    std::string_view position{};
    int recl = 0;
    Handles handles{};  // IOSTAT= or ERR=
};

// The answers of INQUIRE that SWAN asks for. name has no trailing blanks,
// and gfortran leaves NAME= unchanged when named is false.
struct Inquiry {
    bool exist = false;
    bool opened = false;
    int number = -1;
    std::string name;
    bool named = false;
};

// The units of one program. Units 0, 5 and 6 start connected to standard
// error, input and output, as in gfortran.
class Io {
public:
    Io();
    Io(const Io&) = delete;
    Io(Io&&) = delete;
    Io& operator=(const Io&) = delete;
    Io& operator=(Io&&) = delete;
    ~Io();

    // Each returns the statement's IOSTAT value.
    int open(const OpenSpec& spec);
    int close(int unit, std::string_view status = {}, Handles handles = {});
    int rewind(int unit, Handles handles = {});
    int backspace(int unit, Handles handles = {});
    int flush(int unit, Handles handles = {});
    // flush_all_units: every unit's stream writes its buffer to its file, as
    // libgfortran does before EXECUTE_COMMAND_LINE runs a command.
    void flush_all();

    [[nodiscard]] Inquiry inquire_unit(int unit) const;
    [[nodiscard]] Inquiry inquire_file(std::string_view file) const;

    // Formatted or list-directed data transfer. rec is REC= for a unit
    // connected for direct access, and 0 otherwise.
    BARRACUDA_HD Transfer write(int unit, std::string_view format, Handles handles = {},
                                int rec = 0) {
#if defined(__CUDA_ARCH__) && defined(BARRACUDA_DEVICE_DIAGNOSTICS)
        return Transfer(records::write(unit, format.data(), format.size(), handles.end, handles.eor,
                                       handles.error, rec));
#elif defined(__CUDA_ARCH__)
        __trap();
        return Transfer(nullptr);
#else
        return start_write(unit, format, handles, rec);
#endif
    }
    BARRACUDA_HD Transfer write(int unit, const char* format, Handles handles = {}, int rec = 0) {
#if defined(__CUDA_ARCH__) && defined(BARRACUDA_DEVICE_DIAGNOSTICS)
        return Transfer(records::write(unit, format, records::length(format), handles.end,
                                       handles.eor, handles.error, rec));
#elif defined(__CUDA_ARCH__)
        __trap();
        return Transfer(nullptr);
#else
        return start_write(unit, format, handles, rec);
#endif
    }
    Transfer read(int unit, std::string_view format, Handles handles = {}, int rec = 0);

    Transfer write_unformatted(int unit, Handles handles = {}, int rec = 0);
    Transfer read_unformatted(int unit, Handles handles = {}, int rec = 0);

private:
    Transfer start_write(int unit, std::string_view format, Handles handles, int rec);

    std::unique_ptr<detail::UnitTable> units_;
};

// Internal files: a CHARACTER variable or substring is one record.
Transfer write_internal(std::span<char> record, std::string_view format, Handles handles = {});
Transfer read_internal(std::string_view record, std::string_view format, Handles handles = {});

}  // namespace barracuda::fortran
