#ifndef CONCENTRICCYLINDERS_H
#define CONCENTRICCYLINDERS_H

#include "FDM/Yarn.h"

void initConcentricCylinders(const size_t NP, const int NX, const int NY, const int NZ, Yarn::ScalarFieldType F);
void initConcentricCylinders(const size_t NP, const int NX, const int NY, const int NZ, Yarn::ScalarFieldType F, double h);

#endif
