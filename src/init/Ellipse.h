#ifndef ELLIPSE_H
#define ELLIPSE_H

#include "FDM/Yarn.h"

void initEllipse(const size_t NP, const int NX, const int NY, const int NZ, Yarn::ScalarFieldType F, double lc[3], double major_ax, double minor_ax);

#endif
