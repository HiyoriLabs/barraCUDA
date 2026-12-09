// SPDX-License-Identifier: GPL-3.0-or-later
//
// Pins the wall clock of a SWAN build, so that two runs compare byte for byte
// with nothing normalised. DATE_AND_TIME, which OCDTIM calls, is the only clock
// SWAN reads. Link with -Wl,--wrap=_gfortran_date_and_time: each call then goes
// to libgfortran first, and its DATE and TIME are replaced with one fixed time,
// formatted as libgfortran formats them. SWAN ignores ZONE and VALUES.

#include <stdio.h>
#include <string.h>

// The time port-main's program tests give both sides.
enum { kYear = 2026, kMonth = 11, kDay = 29, kHour = 21, kMinute = 4, kSecond = 38, kMilli = 417 };

void __real__gfortran_date_and_time(char* date, char* time, char* zone, void* values,
                                    int date_length, int time_length, int zone_length);

// libgfortran's fstrcpy: text into a Fortran string, cut or padded with blanks.
static void copy_padded(char* to, int length, const char* text) {
    int copied = (int)strlen(text);
    if (copied > length) copied = length;
    memcpy(to, text, (size_t)copied);
    memset(to + copied, ' ', (size_t)(length - copied));
}

void __wrap__gfortran_date_and_time(char* date, char* time, char* zone, void* values,
                                    int date_length, int time_length, int zone_length) {
    __real__gfortran_date_and_time(date, time, zone, values, date_length, time_length,
                                   zone_length);
    char text[16];
    if (date != NULL) {
        snprintf(text, sizeof text, "%04d%02d%02d", kYear, kMonth, kDay);
        copy_padded(date, date_length, text);
    }
    if (time != NULL) {
        snprintf(text, sizeof text, "%02d%02d%02d.%03d", kHour, kMinute, kSecond, kMilli);
        copy_padded(time, time_length, text);
    }
}
