#pragma once

// FFTPACK 5.1's set-up of a complex transform of length n
// (fftpack51.ftn90):
// - R8_MCFTI1: the factors of n into fac, their number into fnf, and the
//   trigonometric tables of each factor's pass into wa, one after another;
// - R8_FACTOR: the factors of n, trying 4, 2, 3, 5 and then the odd numbers
//   from 7, into fac(1..nf);
// - R8_TABLES: the table WA(IDO,IP-1,2) of the cosines and sines of a pass
//   of factor ip on sequences of ido.

namespace barracuda::swan {

void r8_mcfti1(int n, double* wa_, double& fnf, double* fac_);

void r8_factor(int n, int& nf, double* fac_);

void r8_tables(int ido, int ip, double* wa_);

}  // namespace barracuda::swan
