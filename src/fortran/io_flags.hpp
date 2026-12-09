#pragma once

// The connection properties of a unit and the modes of a statement, after
// libgfortran's io.h. Each enumeration keeps libgfortran's order.

namespace barracuda::fortran::detail {

enum class Access { kSequential, kDirect, kAppend, kStream, kUnspecified };
enum class Action { kRead, kWrite, kReadWrite, kUnspecified };
enum class Blank { kNull, kZero, kUnspecified };
enum class Delim { kNone, kApostrophe, kQuote, kUnspecified };
enum class Form { kFormatted, kUnformatted, kUnspecified };
enum class Position { kAsis, kRewind, kAppend, kUnspecified };
enum class Status { kUnknown, kOld, kNew, kScratch, kReplace, kUnspecified };
enum class Pad { kYes, kNo, kUnspecified };
enum class Decimal { kPoint, kComma, kUnspecified };
enum class Round { kUp, kDown, kZero, kNearest, kCompatible, kProcDefined, kUnspecified };
enum class Sign { kProcDefined, kSuppress, kPlus, kUnspecified };
enum class Advance { kYes, kNo, kUnspecified };
enum class Mode { kReading, kWriting, kListReading, kListWriting };
enum class Endfile { kNo, kAt, kAfter };

// current_mode: the access method and form of a statement's unit.
enum class FileMode {
    kFormattedSequential,
    kUnformattedSequential,
    kFormattedDirect,
    kUnformattedDirect,
    kFormattedStream,
    kUnformattedStream,
    kFormattedUnspecified,
};

struct UnitFlags {
    Access access = Access::kUnspecified;
    Action action = Action::kUnspecified;
    Blank blank = Blank::kUnspecified;
    Delim delim = Delim::kUnspecified;
    Form form = Form::kUnspecified;
    bool has_recl = false;
    Position position = Position::kUnspecified;
    Status status = Status::kUnspecified;
    Pad pad = Pad::kUnspecified;
    Decimal decimal = Decimal::kUnspecified;
    Round round = Round::kUnspecified;
    Sign sign = Sign::kUnspecified;
};

// The modes of one statement that edit descriptors read and change: the
// sign, blank and scale factor of dtp->u.p, and the decimal, round, delim
// and pad status that libgfortran keeps on the unit for the statement.
struct EditModes {
    Sign sign = Sign::kUnspecified;
    Blank blank = Blank::kUnspecified;
    Decimal decimal = Decimal::kUnspecified;
    Round round = Round::kUnspecified;
    Delim delim = Delim::kUnspecified;
    Pad pad = Pad::kUnspecified;
    int scale_factor = 0;
    // G0 and the other zero widths: no blanks around the field.
    bool g0_no_blanks = false;
};

}  // namespace barracuda::fortran::detail
