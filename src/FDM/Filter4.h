#ifndef FILTER4_H
#define FILTER4_H

#include "Tulle.h"

// ----------------------------------------------------------------------
//  10th order explicit filter
// ----------------------------------------------------------------------

template<int NX, int NY, int NZ>
class Filter4 {
  public:
    static const int NH=2;

  private:
    typedef Kokkos::DefaultExecutionSpace::size_type size_type;

    typedef typename Yarn::StridedScalarFieldType         Field1DVarType;
    typedef typename Tulle<NX,NY,NZ>::StridedFieldVarType StridedFieldVarType;

    static constexpr double di0 = -  6.0/16.0;
    static constexpr double di1 = +  4.0/16.0;
    static constexpr double di2 = -  1.0/16.0;

    static constexpr double db1_01 = -  1.0/16.0;
    static constexpr double db1_02 = +  2.0/16.0;
    static constexpr double db1_03 = -  1.0/16.0;

    static constexpr double db2_01 = +  2.0/16.0;
    static constexpr double db2_02 = -  5.0/16.0;
    static constexpr double db2_03 = +  4.0/16.0;
    static constexpr double db2_04 = -  1.0/16.0;

  public:
    //---------------------------------------
    struct dfdx{
      static_assert(NX==1 || NX>4, "Filter4 requires 5+ points");
      StridedFieldVarType f;
      Field1DVarType df;
      double scale;
      dfdx(StridedFieldVarType f_, Field1DVarType df_, double scale_): f(f_), df(df_), scale(scale_) {};
      KOKKOS_INLINE_FUNCTION
      void operator()(const size_type n) const {
        int k=n/NX/NY;
        int j=(n-k*NX*NY)/NX;
        int i=(n-k*NX*NY)%NX;
        int l=k*NX*NY+j*NX+i;
        i+=2;
        df(l) = (
                + di2 *( f(i+2,j,k)+f(i-2,j,k) )
                + di1 *( f(i+1,j,k)+f(i-1,j,k) )
                + di0 *( f(i+0,j,k)            )
                );
      }
    };

    //---------------------------------------
    struct dfdy{
      static_assert(NY==1 || NY>4, "Filter4 requires 5+ points");
      StridedFieldVarType f;
      Field1DVarType df;
      double scale;
      dfdy(StridedFieldVarType f_, Field1DVarType df_, double scale_): f(f_), df(df_), scale(scale_) {};
      KOKKOS_INLINE_FUNCTION
      void operator()(const size_type n) const {
        int k=n/NX/NY;
        int j=(n-k*NX*NY)/NX;
        int i=(n-k*NX*NY)%NX;
        int l=k*NX*NY+j*NX+i;
        j+=2;
        df(l) = (
                + di2 *( f(i,j+2,k)+f(i,j-2,k) )
                + di1 *( f(i,j+1,k)+f(i,j-1,k) )
                + di0 *( f(i,j+0,k)            )
                );
      }
    };

    //---------------------------------------
    struct dfdz{
      static_assert(NZ==1 || NZ>4, "Filter4 requires 5+ points");
      StridedFieldVarType f;
      Field1DVarType df;
      double scale;
      dfdz(StridedFieldVarType f_, Field1DVarType df_, double scale_): f(f_), df(df_), scale(scale_) {};
      KOKKOS_INLINE_FUNCTION
      void operator()(const size_type n) const {
        int k=n/NX/NY;
        int j=(n-k*NX*NY)/NX;
        int i=(n-k*NX*NY)%NX;
        int l=(k)*NX*NY+(j)*NX+(i);
        k+=2;
        df(l) = (
                + di2 *( f(i,j,k+2)+f(i,j,k-2) )
                + di1 *( f(i,j,k+1)+f(i,j,k-1) )
                + di0 *( f(i,j,k+0)            )
                );
      }
    };

    //---------------------------------------
    struct dfdx_left_boundary{
      StridedFieldVarType f;
      Field1DVarType df;
      double scale;
      dfdx_left_boundary(StridedFieldVarType f_, Field1DVarType df_, double scale_): f(f_), df(df_), scale(scale_) {};
      KOKKOS_INLINE_FUNCTION
      void operator()(const size_type n) const {
        int k=n/NX/NY;
        int j=(n-k*NX*NY)/NX;
        int i=(n-k*NX*NY)%NX;
        int l=k*NX*NY+j*NX+i;
        if(i==0) df(l) = (
                           db1_01*f(1+ 1,j,k)
                         + db1_02*f(1+ 2,j,k)
                         + db1_03*f(1+ 3,j,k)
                         );
        if(i==1) df(l) = (
                           db2_01*f(1+ 1,j,k)
                         + db2_02*f(1+ 2,j,k)
                         + db2_03*f(1+ 3,j,k)
                         + db2_04*f(1+ 4,j,k)
                         );
      }
    };

    //---------------------------------------
    struct dfdx_right_boundary{
      StridedFieldVarType f;
      Field1DVarType df;
      double scale;
      dfdx_right_boundary(StridedFieldVarType f_, Field1DVarType df_, double scale_): f(f_), df(df_), scale(scale_) {};
      KOKKOS_INLINE_FUNCTION
      void operator()(const size_type n) const {
        int k=n/NX/NY;
        int j=(n-k*NX*NY)/NX;
        int i=(n-k*NX*NY)%NX;
        int l=k*NX*NY+j*NX+i;
        if(i==NX-1-0) df(l) = (
                           db1_01*f(NX+2- 1,j,k)
                         + db1_02*f(NX+2- 2,j,k)
                         + db1_03*f(NX+2- 3,j,k)
                         );
        if(i==NX-1-1) df(l) = (
                           db2_01*f(NX+2- 1,j,k)
                         + db2_02*f(NX+2- 2,j,k)
                         + db2_03*f(NX+2- 3,j,k)
                         + db2_04*f(NX+2- 4,j,k)
                         );
      }
    };

    //---------------------------------------
    struct dfdy_left_boundary{
      StridedFieldVarType f;
      Field1DVarType df;
      double scale;
      dfdy_left_boundary(StridedFieldVarType f_, Field1DVarType df_, double scale_): f(f_), df(df_), scale(scale_) {};
      KOKKOS_INLINE_FUNCTION
      void operator()(const size_type n) const {
        int k=n/NX/NY;
        int j=(n-k*NX*NY)/NX;
        int i=(n-k*NX*NY)%NX;
        int l=k*NX*NY+j*NX+i;
        if(j==0) df(l) = (
                           db1_01*f(i,1+ 1,k)
                         + db1_02*f(i,1+ 2,k)
                         + db1_03*f(i,1+ 3,k)
                         );
        if(j==1) df(l) = (
                           db2_01*f(i,1+ 1,k)
                         + db2_02*f(i,1+ 2,k)
                         + db2_03*f(i,1+ 3,k)
                         + db2_04*f(i,1+ 4,k)
                         );
      }
    };

    //---------------------------------------
    struct dfdy_right_boundary{
      StridedFieldVarType f;
      Field1DVarType df;
      double scale;
      dfdy_right_boundary(StridedFieldVarType f_, Field1DVarType df_, double scale_): f(f_), df(df_), scale(scale_) {};
      KOKKOS_INLINE_FUNCTION
      void operator()(const size_type n) const {
        int k=n/NX/NY;
        int j=(n-k*NX*NY)/NX;
        int i=(n-k*NX*NY)%NX;
        int l=k*NX*NY+j*NX+i;
        if(j==NY-1-0) df(l) = (
                           db1_01*f(i,NY+2- 1,k)
                         + db1_02*f(i,NY+2- 2,k)
                         + db1_03*f(i,NY+2- 3,k)
                         );
        if(j==NY-1-1) df(l) = (
                           db2_01*f(i,NY+2- 1,k)
                         + db2_02*f(i,NY+2- 2,k)
                         + db2_03*f(i,NY+2- 3,k)
                         + db2_04*f(i,NY+2- 4,k)
                         );
      }
    };

    //---------------------------------------
    struct dfdz_left_boundary{
      StridedFieldVarType f;
      Field1DVarType df;
      double scale;
      dfdz_left_boundary(StridedFieldVarType f_, Field1DVarType df_, double scale_): f(f_), df(df_), scale(scale_) {};
      KOKKOS_INLINE_FUNCTION
      void operator()(const size_type n) const {
        int k=n/NX/NY;
        int j=(n-k*NX*NY)/NX;
        int i=(n-k*NX*NY)%NX;
        int l=k*NX*NY+j*NX+i;
        if(k==0) df(l) = (
                           db1_01*f(i,j,1+ 1)
                         + db1_02*f(i,j,1+ 2)
                         + db1_03*f(i,j,1+ 3)
                         );
        if(k==1) df(l) = (
                           db2_01*f(i,j,1+ 1)
                         + db2_02*f(i,j,1+ 2)
                         + db2_03*f(i,j,1+ 3)
                         + db2_04*f(i,j,1+ 4)
                         );
      }
    };

    //---------------------------------------
    struct dfdz_right_boundary{
      StridedFieldVarType f;
      Field1DVarType df;
      double scale;
      dfdz_right_boundary(StridedFieldVarType f_, Field1DVarType df_, double scale_): f(f_), df(df_), scale(scale_) {};
      KOKKOS_INLINE_FUNCTION
      void operator()(const size_type n) const {
        int k=n/NX/NY;
        int j=(n-k*NX*NY)/NX;
        int i=(n-k*NX*NY)%NX;
        int l=k*NX*NY+j*NX+i;
        if(k==NZ-1-0) df(l) = (
                           db1_01*f(i,j,NZ+2- 1)
                         + db1_02*f(i,j,NZ+2- 2)
                         + db1_03*f(i,j,NZ+2- 3)
                         );
        if(k==NZ-1-1) df(l) = (
                           db2_01*f(i,j,NZ+2- 1)
                         + db2_02*f(i,j,NZ+2- 2)
                         + db2_03*f(i,j,NZ+2- 3)
                         + db2_04*f(i,j,NZ+2- 4)
                         );
      }
    };

};

#endif
