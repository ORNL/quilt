#ifndef FILTER2_H
#define FILTER2_H

#include "Tulle.h"

// ----------------------------------------------------------------------
//  2nd order explicit filter
// ----------------------------------------------------------------------

template<int NX, int NY, int NZ>
class Filter2 {
  public:
    static const int NH=1;

  private:
    typedef Kokkos::DefaultExecutionSpace::size_type size_type;

    typedef typename Yarn::StridedScalarFieldType         Field1DVarType;
    typedef typename Tulle<NX,NY,NZ>::StridedFieldVarType StridedFieldVarType;

    static constexpr double di0 = -  2.0/4.0;
    static constexpr double di1 = +  1.0/4.0;

    static constexpr double db1_01 = -  1.0/4.0;
    static constexpr double db1_02 = +  1.0/4.0;

  public:
    //---------------------------------------
    struct dfdx{
      static_assert(NX==1 || NX>2, "Filter2 requires 3+ points");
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
        i+=1;
        df(l) = (
                + di1 *( f(i+1,j,k)+f(i-1,j,k) )
                + di0 *( f(i+0,j,k)            )
                );
      }
    };

    //---------------------------------------
    struct dfdy{
      static_assert(NY==1 || NY>2, "Filter2 requires 3+ points");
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
        j+=1;
        df(l) = (
                + di1 *( f(i,j+1,k)+f(i,j-1,k) )
                + di0 *( f(i,j+0,k)            )
                );
      }
    };

    //---------------------------------------
    struct dfdz{
      static_assert(NZ==1 || NZ>2, "Filter2 requires 3+ points");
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
        k+=1;
        df(l) = (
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
                           db1_01*f(0+ 1,j,k)
                         + db1_02*f(0+ 2,j,k)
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
                           db1_01*f(NX+1- 1,j,k)
                         + db1_02*f(NX+1- 2,j,k)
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
                           db1_01*f(i,0+ 1,k)
                         + db1_02*f(i,0+ 2,k)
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
                           db1_01*f(i,NY+1- 1,k)
                         + db1_02*f(i,NY+1- 2,k)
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
                           db1_01*f(i,j,0+ 1)
                         + db1_02*f(i,j,0+ 2)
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
                           db1_01*f(i,j,NZ+1- 1)
                         + db1_02*f(i,j,NZ+1- 2)
                         );
      }
    };

};

#endif
