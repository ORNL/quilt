#ifndef DENDRITE_H
#define DENDRITE_H

#include "FDM/Yarn.h"

void initDendrite(const int NX, const int NY, const int NZ, Yarn::ScalarFieldType F, 
       double R0, double Rb, double M, double theta0);

#endif
