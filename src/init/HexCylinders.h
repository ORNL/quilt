#ifndef HEXCYLINDERS_H
#define HEXCYLINDERS_H

#include "FDM/Yarn.h"

void initHexCylinders(const size_t NP, const int NX, const int NY, const int NZ, 
                       Yarn::ScalarFieldType F,
                       double r1, double r2 );
#endif
