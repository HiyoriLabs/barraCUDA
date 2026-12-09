#pragma once
// BarraCUDA: CUDA port of SWAN 41.51
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// Ported from SWAN 41.51, Copyright (C) 1993-2024
// Delft University of Technology. Modified 2026.
//
// SPDX-License-Identifier: GPL-3.0-or-later

// The output quantities' names, units and value ranges, OVKEYW, OVSNAM,
// OVLNAM, OVUNIT, OVLLIM, OVULIM, OVLEXP and OVHEXP, as SWINIT
// (swanmain.ftn) sets them, with the default units; the kinds and exception
// values are in quantities.hpp.

#include <array>
#include <string_view>

#include "model/modules.hpp"
#include "quantities.hpp"

namespace barracuda::swan::testing {

struct QuantityName {
    int ivtype;
    std::string_view keyw;
    std::string_view snam;
    std::string_view lnam;
    std::string_view unit;
    float llim;
    float ulim;
    float lexp;
    float hexp;
};

inline constexpr std::array<QuantityName, 155> kQuantityNames{{
    {1, "XP", "Xp", "X user coordinate", "m", -1.0e10F, 1.0e10F, -1.0e10F, 1.0e10F},
    {2, "YP", "Yp", "Y user coordinate", "m", -1.0e10F, 1.0e10F, -1.0e10F, 1.0e10F},
    {3, "DIST", "Dist", "distance along output curve", "m", 0.0F, 1.0e10F, 0.0F, 1.0e10F},
    {4, "DEP", "Depth", "Depth", "m", -1.0e4F, 1.0e4F, -100.0F, 100.0F},
    {5, "VEL", "Vel", "Current velocity", "m/s", -100.0F, 100.0F, -2.0F, 2.0F},
    {6, "UBOT", "Ubot", "RMS of maxima of orbital velocity near the bottom", "m/s", 0.0F, 10.0F,
     0.0F, 1.0F},
    {7, "DISS", "Dissip", "Energy dissipation", "m2/s", 0.0F, 1000.0F, 0.0F, 0.1F},
    {8, "QB", "Qb", "Fraction breaking waves", " ", 0.0F, 1.0F, 0.0F, 1.0F},
    {9, "LEA", "Leak", "Energy leak over spectral boundaries", "m2/s", 0.0F, 1000.0F, 0.0F, 100.0F},
    {10, "HS", "Hsig", "Significant wave height", "m", 0.0F, 100.0F, 0.0F, 10.0F},
    {11, "TM01", "Tm01", "Average absolute wave period", "sec", 0.0F, 1000.0F, 0.0F, 100.0F},
    {12, "RTP", "RTpeak", "Relative peak period", "sec", 0.0F, 1000.0F, 0.0F, 100.0F},
    {13, "DIR", "Dir", "Average wave direction", "degr", 0.0F, 360.0F, 0.0F, 360.0F},
    {14, "PDI", "PkDir", "direction of the peak of the spectrum", "degr", 0.0F, 360.0F, 0.0F,
     360.0F},
    {15, "TDI", "TDir", "direction of the energy transport", "degr", 0.0F, 360.0F, 0.0F, 360.0F},
    {16, "DSPR", "Dspr", "directional spreading", "degr", 0.0F, 360.0F, 0.0F, 60.0F},
    {17, "WLEN", "Wlen", "Average wave length", "m", 0.0F, 1000.0F, 0.0F, 200.0F},
    {18, "STEE", "Steepn", "Wave steepness", " ", 0.0F, 1.0F, 0.0F, 0.1F},
    {19, "TRA", "Transp", "Wave energy transport", "m3/s", -100.0F, 100.0F, -10.0F, 10.0F},
    {20, "FOR", "WForce", "Wave driven force per unit surface", "N/m2", -1.0e5F, 1.0e5F, -10.0F,
     10.0F},
    {21, "AAAA", "AcDens", "spectral action density", "m2s", 0.0F, 1000.0F, 0.0F, 100.0F},
    {22, "EEEE", "EnDens", "spectral energy density", "m2", 0.0F, 1000.0F, 0.0F, 100.0F},
    {23, "AAAA", "Aux", "auxiliary variable", " ", -1.0e10F, 1.0e10F, -1.0e10F, 1.0e10F},
    {24, "XC", "Xc", "X computational grid coordinate", " ", 0.0F, 1000.0F, 0.0F, 100.0F},
    {25, "YC", "Yc", "Y computational grid coordinate", " ", 0.0F, 1000.0F, 0.0F, 100.0F},
    {26, "WIND", "Windv", "Wind velocity at 10 m above sea level", "m/s", -100.0F, 100.0F, -50.0F,
     50.0F},
    {27, "FRC", "FrCoef", "Bottom friction coefficient", " ", 0.0F, 1.0F, 0.0F, 1.0F},
    {28, "RTM01", "RTm01", "Average relative wave period", "sec", 0.0F, 1000.0F, 0.0F, 100.0F},
    {29, "EEEE", "EnDens", "energy density integrated over direction", "m2", 0.0F, 1000.0F, 0.0F,
     100.0F},
    {30, "DHS", "dHs", "difference in Hs between iterations", "m", 0.0F, 100.0F, 0.0F, 1.0F},
    {31, "DRTM01", "dTm", "difference in Tm between iterations", "sec", 0.0F, 100.0F, 0.0F, 2.0F},
    {32, "TM02", "Tm02", "Zero-crossing period", "sec", 0.0F, 1000.0F, 0.0F, 100.0F},
    {33, "FSPR", "FSpr", "Frequency spectral width (Kappa)", " ", 0.0F, 1.0F, 0.0F, 1.0F},
    {34, "URMS", "Urms", "RMS of orbital velocity near the bottom", "m/s", 0.0F, 10.0F, 0.0F, 1.0F},
    {35, "UFRI", "Ufric", "Friction velocity", "m/s", 0.0F, 10.0F, 0.0F, 1.0F},
    {36, "ZLEN", "Zlen", "Zero velocity thickness of boundary layer", "m", 0.0F, 1.0F, 0.0F, 1.0F},
    {37, "TAUW", "TauW", "    ", " ", 0.0F, 10.0F, 0.0F, 1.0F},
    {38, "CDRAG", "Cdrag", "Drag coefficient", " ", 0.0F, 1.0F, 0.0F, 1.0F},
    {39, "SETUP", "Setup", "Setup due to waves", "m", -1.0F, 1.0F, -1.0F, 1.0F},
    {40, "TIME", "Time", "Date-time", " ", 0.0F, 1.0F, 0.0F, 1.0F},
    {41, "TSEC", "Tsec", "Time in seconds from reference time", "s", 0.0F, 100000.0F, -100000.0F,
     1000000.0F},
    {42, "PER", "Period", "Average absolute wave period", "sec", 0.0F, 1000.0F, 0.0F, 100.0F},
    {43, "RPER", "RPer", "Average relative wave period", "sec", 0.0F, 1000.0F, 0.0F, 100.0F},
    {44, "HSWE", "Hswell", "Wave height of swell part", "m", 0.0F, 100.0F, 0.0F, 10.0F},
    {45, "URSELL", "Ursell", "Ursell number", " ", 0.0F, 1.0F, 0.0F, 1.0F},
    {46, "ASTD", "ASTD", "Air-Sea temperature difference", "K", -50.0F, 50.0F, -10.0F, 10.0F},
    {47, "TMM10", "Tm_10", "Average absolute wave period", "sec", 0.0F, 1000.0F, 0.0F, 100.0F},
    {48, "RTMM10", "RTm_10", "Average relative wave period", "sec", 0.0F, 1000.0F, 0.0F, 100.0F},
    {49, "DIFPAR", "DifPar", "Diffraction parameter", " ", -50.0F, 50.0F, -10.0F, 10.0F},
    {50, "TMBOT", "TmBot", "Near bottom wave period", "sec", 0.0F, 1000.0F, 0.0F, 100.0F},
    {51, "WATL", "Watlev", "Water level", "m", -1.0e4F, 1.0e4F, -100.0F, 100.0F},
    {52, "BOTL", "Botlev", "Bottom level", "m", -1.0e4F, 1.0e4F, -100.0F, 100.0F},
    {53, "TPS", "TPsmoo", "Relative peak period (smooth)", "sec", 0.0F, 1000.0F, 0.0F, 100.0F},
    {54, "DISB", "Sfric", "Bottom friction dissipation", "m2/s", 0.0F, 1000.0F, 0.0F, 0.1F},
    {55, "DISSU", "Ssurf", "Surf breaking dissipation", "m2/s", 0.0F, 1000.0F, 0.0F, 0.1F},
    {56, "DISW", "Swcap", "Whitecapping dissipation", "m2/s", 0.0F, 1000.0F, 0.0F, 0.1F},
    {57, "DISV", "Sveg", "Vegetation dissipation", "m2/s", 0.0F, 1000.0F, 0.0F, 0.1F},
    {58, "QP", "Qp", "Peakedness", " ", 0.0F, 1.0F, 0.0F, 1.0F},
    {59, "BFI", "BFI", "Benjamin-Feir index", " ", 0.0F, 1000.0F, 0.0F, 1000.0F},
    {60, "GENE", "Genera", "Energy generation", "m2/s", 0.0F, 1000.0F, 0.0F, 0.1F},
    {61, "GENW", "Swind", "Wind source term", "m2/s", 0.0F, 1000.0F, 0.0F, 0.1F},
    {62, "REDI", "Redist", "Energy redistribution", "m2/s", 0.0F, 1000.0F, 0.0F, 0.1F},
    {63, "REDQ", "Snl4", "Total absolute 4-wave interaction", "m2/s", 0.0F, 1000.0F, 0.0F, 0.1F},
    {64, "REDT", "Snl3", "Total absolute 3-wave interaction", "m2/s", 0.0F, 1000.0F, 0.0F, 0.1F},
    {65, "PROPA", "Propag", "Energy propagation", "m2/s", 0.0F, 1000.0F, 0.0F, 0.1F},
    {66, "PROPX", "Propxy", "xy-propagation", "m2/s", 0.0F, 1000.0F, 0.0F, 0.1F},
    {67, "PROPT", "Propth", "theta-propagation", "m2/s", 0.0F, 1000.0F, 0.0F, 0.1F},
    {68, "PROPS", "Propsi", "sigma-propagation", "m2/s", 0.0F, 1000.0F, 0.0F, 0.1F},
    {69, "RADS", "Radstr", "Radiation stress", "m2/s", 0.0F, 1000.0F, 0.0F, 0.1F},
    {70, "NPL", "Nplant", "Plants per m2", "1/m2", 0.0F, 1000.0F, 0.0F, 100.0F},
    {71, "LWAVP", "Lwavp", "Peak wave length", "m", 0.0F, 1000.0F, 0.0F, 200.0F},
    {72, "DISTU", "Stur", "Turbulent dissipation", "m2/s", 0.0F, 1000.0F, 0.0F, 0.1F},
    {73, "TURB", "Turb", "Turbulent viscosity", "m2/s", 0.0F, 10.0F, 0.0F, 100.0F},
    {74, "DISM", "Smud", "Fluid mud dissipation", "m2/s", 0.0F, 1000.0F, 0.0F, 0.1F},
    {75, "DISSW", "Sswell", "Swell dissipation", "m2/s", 0.0F, 1000.0F, 0.0F, 0.1F},
    {76, "DISI", "Sice", "Sea ice dissipation", "m2/s", 0.0F, 1000.0F, 0.0F, 0.1F},
    {77, "AICE", "aice", "ice concentration (fraction)", " ", 0.0F, 1.0F, 0.0F, 1.0F},
    {78, "HICE", "hice", "ice thickness", "m", 0.0F, 100.0F, 0.0F, 10.0F},
    {79, "REDB", "Sbragg", "Total absolute Bragg scattering", "m2/s", 0.0F, 1000.0F, 0.0F, 0.1F},
    {80, "REDC", "Sqc", "Total absolute QC scattering", "m2/s", 0.0F, 1000.0F, 0.0F, 0.1F},
    {81, "HBIG", "HBig", "Bound ig wave height", "m", 0.0F, 100.0F, 0.0F, 10.0F},
    {82, "GAMMA", "Gamma", "Breaker index", " ", 0.0F, 1.0F, 0.0F, 1.0F},
    {83, "BIPH", "Biph", "Biphase", "degr", 0.0F, 360.0F, 0.0F, 60.0F},
    {100, "PTHS", "HsPT01", "Wave height of partition 01", "m", 0.0F, 100.0F, 0.0F, 10.0F},
    {101, "PT02HS", "HsPT02", "Wave height of partition 02", "m", 0.0F, 100.0F, 0.0F, 10.0F},
    {102, "PT03HS", "HsPT03", "Wave height of partition 03", "m", 0.0F, 100.0F, 0.0F, 10.0F},
    {103, "PT04HS", "HsPT04", "Wave height of partition 04", "m", 0.0F, 100.0F, 0.0F, 10.0F},
    {104, "PT05HS", "HsPT05", "Wave height of partition 05", "m", 0.0F, 100.0F, 0.0F, 10.0F},
    {105, "PT06HS", "HsPT06", "Wave height of partition 06", "m", 0.0F, 100.0F, 0.0F, 10.0F},
    {106, "PT07HS", "HsPT07", "Wave height of partition 07", "m", 0.0F, 100.0F, 0.0F, 10.0F},
    {107, "PT08HS", "HsPT08", "Wave height of partition 08", "m", 0.0F, 100.0F, 0.0F, 10.0F},
    {108, "PT09HS", "HsPT09", "Wave height of partition 09", "m", 0.0F, 100.0F, 0.0F, 10.0F},
    {109, "PT10HS", "HsPT10", "Wave height of partition 10", "m", 0.0F, 100.0F, 0.0F, 10.0F},
    {110, "PTRTP", "TpPT01", "Relative peak period of partition 01", "sec", 0.0F, 1000.0F, 0.0F,
     100.0F},
    {111, "PT02RTP", "TpPT02", "Relative peak period of partition 02", "sec", 0.0F, 1000.0F, 0.0F,
     100.0F},
    {112, "PT03RTP", "TpPT03", "Relative peak period of partition 03", "sec", 0.0F, 1000.0F, 0.0F,
     100.0F},
    {113, "PT04RTP", "TpPT04", "Relative peak period of partition 04", "sec", 0.0F, 1000.0F, 0.0F,
     100.0F},
    {114, "PT05RTP", "TpPT05", "Relative peak period of partition 05", "sec", 0.0F, 1000.0F, 0.0F,
     100.0F},
    {115, "PT06RTP", "TpPT06", "Relative peak period of partition 06", "sec", 0.0F, 1000.0F, 0.0F,
     100.0F},
    {116, "PT07RTP", "TpPT07", "Relative peak period of partition 07", "sec", 0.0F, 1000.0F, 0.0F,
     100.0F},
    {117, "PT08RTP", "TpPT08", "Relative peak period of partition 08", "sec", 0.0F, 1000.0F, 0.0F,
     100.0F},
    {118, "PT09RTP", "TpPT09", "Relative peak period of partition 09", "sec", 0.0F, 1000.0F, 0.0F,
     100.0F},
    {119, "PT10RTP", "TpPT10", "Relative peak period of partition 10", "sec", 0.0F, 1000.0F, 0.0F,
     100.0F},
    {120, "PTWLEN", "WlPT01", "Average wave length of partition 01", "m", 0.0F, 1000.0F, 0.0F,
     200.0F},
    {121, "PT02WLEN", "WlPT02", "Average wave length of partition 02", "m", 0.0F, 1000.0F, 0.0F,
     200.0F},
    {122, "PT03WLEN", "WlPT03", "Average wave length of partition 03", "m", 0.0F, 1000.0F, 0.0F,
     200.0F},
    {123, "PT04WLEN", "WlPT04", "Average wave length of partition 04", "m", 0.0F, 1000.0F, 0.0F,
     200.0F},
    {124, "PT05WLEN", "WlPT05", "Average wave length of partition 05", "m", 0.0F, 1000.0F, 0.0F,
     200.0F},
    {125, "PT06WLEN", "WlPT06", "Average wave length of partition 06", "m", 0.0F, 1000.0F, 0.0F,
     200.0F},
    {126, "PT07WLEN", "WlPT07", "Average wave length of partition 07", "m", 0.0F, 1000.0F, 0.0F,
     200.0F},
    {127, "PT08WLEN", "WlPT08", "Average wave length of partition 08", "m", 0.0F, 1000.0F, 0.0F,
     200.0F},
    {128, "PT09WLEN", "WlPT09", "Average wave length of partition 09", "m", 0.0F, 1000.0F, 0.0F,
     200.0F},
    {129, "PT10WLEN", "WlPT10", "Average wave length of partition 10", "m", 0.0F, 1000.0F, 0.0F,
     200.0F},
    {130, "PTDIR", "DrPT01", "Average wave direction of partition 01", "degr", 0.0F, 360.0F, 0.0F,
     360.0F},
    {131, "PT02DIR", "DrPT02", "Average wave direction of partition 02", "degr", 0.0F, 360.0F, 0.0F,
     360.0F},
    {132, "PT03DIR", "DrPT03", "Average wave direction of partition 03", "degr", 0.0F, 360.0F, 0.0F,
     360.0F},
    {133, "PT04DIR", "DrPT04", "Average wave direction of partition 04", "degr", 0.0F, 360.0F, 0.0F,
     360.0F},
    {134, "PT05DIR", "DrPT05", "Average wave direction of partition 05", "degr", 0.0F, 360.0F, 0.0F,
     360.0F},
    {135, "PT06DIR", "DrPT06", "Average wave direction of partition 06", "degr", 0.0F, 360.0F, 0.0F,
     360.0F},
    {136, "PT07DIR", "DrPT07", "Average wave direction of partition 07", "degr", 0.0F, 360.0F, 0.0F,
     360.0F},
    {137, "PT08DIR", "DrPT08", "Average wave direction of partition 08", "degr", 0.0F, 360.0F, 0.0F,
     360.0F},
    {138, "PT09DIR", "DrPT09", "Average wave direction of partition 09", "degr", 0.0F, 360.0F, 0.0F,
     360.0F},
    {139, "PT10DIR", "DrPT10", "Average wave direction of partition 10", "degr", 0.0F, 360.0F, 0.0F,
     360.0F},
    {140, "PTDSPR", "DsPT01", "Directional spreading of partition 01", "degr", 0.0F, 360.0F, 0.0F,
     60.0F},
    {141, "PT02DSPR", "DsPT02", "Directional spreading of partition 02", "degr", 0.0F, 360.0F, 0.0F,
     60.0F},
    {142, "PT03DSPR", "DsPT03", "Directional spreading of partition 03", "degr", 0.0F, 360.0F, 0.0F,
     60.0F},
    {143, "PT04DSPR", "DsPT04", "Directional spreading of partition 04", "degr", 0.0F, 360.0F, 0.0F,
     60.0F},
    {144, "PT05DSPR", "DsPT05", "Directional spreading of partition 05", "degr", 0.0F, 360.0F, 0.0F,
     60.0F},
    {145, "PT06DSPR", "DsPT06", "Directional spreading of partition 06", "degr", 0.0F, 360.0F, 0.0F,
     60.0F},
    {146, "PT07DSPR", "DsPT07", "Directional spreading of partition 07", "degr", 0.0F, 360.0F, 0.0F,
     60.0F},
    {147, "PT08DSPR", "DsPT08", "Directional spreading of partition 08", "degr", 0.0F, 360.0F, 0.0F,
     60.0F},
    {148, "PT09DSPR", "DsPT09", "Directional spreading of partition 09", "degr", 0.0F, 360.0F, 0.0F,
     60.0F},
    {149, "PT10DSPR", "DsPT10", "Directional spreading of partition 10", "degr", 0.0F, 360.0F, 0.0F,
     60.0F},
    {150, "PTWFRAC", "WfPT01", "Wind fraction of partition 01", " ", 0.0F, 1.0F, 0.0F, 1.0F},
    {151, "PT02WFRAC", "WfPT02", "Wind fraction of partition 02", " ", 0.0F, 1.0F, 0.0F, 1.0F},
    {152, "PT03WFRAC", "WfPT03", "Wind fraction of partition 03", " ", 0.0F, 1.0F, 0.0F, 1.0F},
    {153, "PT04WFRAC", "WfPT04", "Wind fraction of partition 04", " ", 0.0F, 1.0F, 0.0F, 1.0F},
    {154, "PT05WFRAC", "WfPT05", "Wind fraction of partition 05", " ", 0.0F, 1.0F, 0.0F, 1.0F},
    {155, "PT06WFRAC", "WfPT06", "Wind fraction of partition 06", " ", 0.0F, 1.0F, 0.0F, 1.0F},
    {156, "PT07WFRAC", "WfPT07", "Wind fraction of partition 07", " ", 0.0F, 1.0F, 0.0F, 1.0F},
    {157, "PT08WFRAC", "WfPT08", "Wind fraction of partition 08", " ", 0.0F, 1.0F, 0.0F, 1.0F},
    {158, "PT09WFRAC", "WfPT09", "Wind fraction of partition 09", " ", 0.0F, 1.0F, 0.0F, 1.0F},
    {159, "PT10WFRAC", "WfPT10", "Wind fraction of partition 10", " ", 0.0F, 1.0F, 0.0F, 1.0F},
    {160, "PTSTEE", "StPT01", "Wave steepness of partition 01", " ", 0.0F, 1.0F, 0.0F, 0.1F},
    {161, "PT02STEE", "StPT02", "Wave steepness of partition 02", " ", 0.0F, 1.0F, 0.0F, 0.1F},
    {162, "PT03STEE", "StPT03", "Wave steepness of partition 03", " ", 0.0F, 1.0F, 0.0F, 0.1F},
    {163, "PT04STEE", "StPT04", "Wave steepness of partition 04", " ", 0.0F, 1.0F, 0.0F, 0.1F},
    {164, "PT05STEE", "StPT05", "Wave steepness of partition 05", " ", 0.0F, 1.0F, 0.0F, 0.1F},
    {165, "PT06STEE", "StPT06", "Wave steepness of partition 06", " ", 0.0F, 1.0F, 0.0F, 0.1F},
    {166, "PT07STEE", "StPT07", "Wave steepness of partition 07", " ", 0.0F, 1.0F, 0.0F, 0.1F},
    {167, "PT08STEE", "StPT08", "Wave steepness of partition 08", " ", 0.0F, 1.0F, 0.0F, 0.1F},
    {168, "PT09STEE", "StPT09", "Wave steepness of partition 09", " ", 0.0F, 1.0F, 0.0F, 0.1F},
    {169, "PT10STEE", "StPT10", "Wave steepness of partition 10", " ", 0.0F, 1.0F, 0.0F, 0.1F},
    {170, "PARTIT", "PARTIT", "Spectral partions of all parameters", "m", 0.0F, 100.0F, 0.0F,
     10.0F},
    {171, "NPART", "Npart", "Number of spectral partions", "m", 0.0F, 100.0F, 0.0F, 10.0F},
}};

// All of SWINIT's properties of the output quantities.
inline void set_quantity_names(model::Modules& m) {
    set_quantities(m);
    for (const auto& q : kQuantityNames) {
        m.swcomm1.ovkeyw(q.ivtype) = q.keyw;
        m.swcomm1.ovsnam(q.ivtype) = q.snam;
        m.swcomm1.ovlnam(q.ivtype) = q.lnam;
        m.swcomm1.ovunit(q.ivtype) = q.unit;
        m.swcomm1.ovllim(q.ivtype) = q.llim;
        m.swcomm1.ovulim(q.ivtype) = q.ulim;
        m.swcomm1.ovlexp(q.ivtype) = q.lexp;
        m.swcomm1.ovhexp(q.ivtype) = q.hexp;
    }
}

}  // namespace barracuda::swan::testing
