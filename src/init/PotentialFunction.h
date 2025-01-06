#ifndef POTENTIALFUNCTION_H
#define POTENTIALFUNCTION_H

#include "FDM/Tulle.h"
#include "FDM/Inego.h"
#include "FDM/BCClass.h"

#if defined(__CUDACC__) || defined(__HIPCC__)
  #include <thrust/tuple.h>
  namespace TUP=thrust;
#else
  #include <tuple>
  namespace TUP=std;
#endif

template<int NX, int NY, int NZ>
class potentialfunction : public BC<NX,NY,NZ> {
  private:
    typedef          Tulle<NX,NY,NZ> TulleIntrr;
    typedef typename TulleIntrr::StridedFieldVarType StridedFieldVarType; 

  public: 
    // B.C. needs access to 'grid' from device. 
    // Following is copied from Greige class. Need 
    // a better implementation. 
    KOKKOS_FUNCTION
    static double coord (double x0, double dx, int i) {
      return x0+double(i)*dx;
    };

    void x_lft(StridedFieldVarType f) {
      const double Uinf = param.getfloat("Uinf");
      const double a    = param.getfloat("radius");
      const int    xrank= cartcomm.x.rank();
      const int    xsize= cartcomm.x.size();
      const int    yrank= cartcomm.y.rank();
      const int    ysize= cartcomm.y.size();
      const double x0   = grid.x(0);
      const double y0   = grid.y(0);
      const double delx = param.getfloat("delx");
      const double dely = param.getfloat("dely");
      Kokkos::parallel_for(NY*NZ, KOKKOS_LAMBDA(const size_t n) {
        int i,j,k;
        TUP::tie(i,j,k)=Inego<1 ,NY,NZ>(n);
        double x1 = coord(x0, delx, xrank*NX+i);
        double y1 = coord(y0, dely, yrank*NY+j);
        double theta = atan2(y1,x1);
        double r = sqrt(x1*x1+y1*y1);
        double val = Uinf*r*cos(theta)*(1.+a*a/r/r);
        f(0,j,k)=val;
      } );
    }
    void x_rgt(StridedFieldVarType f) {
      const double Uinf = param.getfloat("Uinf");
      const double a    = param.getfloat("radius");
      const int    xrank= cartcomm.x.rank();
      const int    xsize= cartcomm.x.size();
      const int    yrank= cartcomm.y.rank();
      const int    ysize= cartcomm.y.size();
      const double x0   = grid.x(0);
      const double y0   = grid.y(0);
      const double delx = param.getfloat("delx");
      const double dely = param.getfloat("dely");
      Kokkos::parallel_for(NY*NZ, KOKKOS_LAMBDA(const size_t n) {
        int i,j,k;
        TUP::tie(i,j,k)=Inego<1 ,NY,NZ>(n);
        double x1 = coord(x0, delx, xrank*NX+NX-1);
        double y1 = coord(y0, dely, yrank*NY+j   );
        double theta = atan2(y1,x1);
        double r = sqrt(x1*x1+y1*y1);
        double val = Uinf*r*cos(theta)*(1.+a*a/r/r);
        f(1,j,k)=val;
      } );
    }
    void y_lft(StridedFieldVarType f) {
      const double Uinf = param.getfloat("Uinf");
      const double a    = param.getfloat("radius");
      const int    xrank= cartcomm.x.rank();
      const int    xsize= cartcomm.x.size();
      const int    yrank= cartcomm.y.rank();
      const int    ysize= cartcomm.y.size();
      const double x0   = grid.x(0);
      const double y0   = grid.y(0);
      const double delx = param.getfloat("delx");
      const double dely = param.getfloat("dely");
      Kokkos::parallel_for(NX*NZ, KOKKOS_LAMBDA(const size_t n) {
        int i,j,k;
        TUP::tie(i,j,k)=Inego<NX,1 ,NZ>(n);
        double x1 = coord(x0, delx, xrank*NX+i);
        double y1 = coord(y0, dely, yrank*NY+j);
        double theta = atan2(y1,x1);
        double r = sqrt(x1*x1+y1*y1);
        double val = Uinf*r*cos(theta)*(1.+a*a/r/r);
        f(i,0,k)=val;
      } );
    }
    void y_rgt(StridedFieldVarType f) {
      const double Uinf = param.getfloat("Uinf");
      const double a    = param.getfloat("radius");
      const int    xrank= cartcomm.x.rank();
      const int    xsize= cartcomm.x.size();
      const int    yrank= cartcomm.y.rank();
      const int    ysize= cartcomm.y.size();
      const double x0   = grid.x(0);
      const double y0   = grid.y(0);
      const double delx = param.getfloat("delx");
      const double dely = param.getfloat("dely");
      Kokkos::parallel_for(NX*NZ, KOKKOS_LAMBDA(const size_t n) {
        int i,j,k;
        TUP::tie(i,j,k)=Inego<NX,1 ,NZ>(n);
        double x1 = coord(x0, delx, xrank*NX+i   );
        double y1 = coord(y0, dely, yrank*NY+NY-1);
        double theta = atan2(y1,x1);
        double r = sqrt(x1*x1+y1*y1);
        double val = Uinf*r*cos(theta)*(1.+a*a/r/r);
        f(i,1,k)=val;
      } );
    }
    void z_lft(StridedFieldVarType f) {
      const double val = param.getfloat("zl_val");
      Kokkos::parallel_for(NX*NY, KOKKOS_LAMBDA(const size_t n) {
        int i,j,k;
        TUP::tie(i,j,k)=Inego<NX,NY,1 >(n);
        f(i,j,0)=val;
      } );
    }
    void z_rgt(StridedFieldVarType f) {
      const double val = param.getfloat("zr_val");
      Kokkos::parallel_for(NX*NY, KOKKOS_LAMBDA(const size_t n) {
        int i,j,k;
        TUP::tie(i,j,k)=Inego<NX,NY,1 >(n);
        f(i,j,1)=val;
      } );
    }
};

#endif
