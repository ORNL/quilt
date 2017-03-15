#ifndef TWILL_H
#define TWILL_H

#include <Kokkos_Core.hpp>
#include "Tulle.h"

template<int NX, int NY, int NZ, int NH=4>
class Twill{
  private:
    typedef Kokkos::DefaultExecutionSpace::size_type size_type; 
    typedef typename Yarn::StridedScalarFieldType    Field1DVarType;
    typedef typename Tulle<NX,NY,NZ>::StridedFieldVarType StridedFieldVarType;

  public: 
    typedef Kokkos::View<double [NH][NY][NZ]> GhostXVarType; 
    typedef Kokkos::View<double [NX][NH][NZ]> GhostYVarType; 
    typedef Kokkos::View<double [NX][NY][NH]> GhostZVarType; 

    //---------------------------------------
    struct packghostx{
      GhostXVarType gl, gr; 
      Field1DVarType f; 
      packghostx(Field1DVarType f_, GhostXVarType gl_, GhostXVarType gr_): f(f_), gl(gl_), gr(gr_) {}; 
      KOKKOS_INLINE_FUNCTION
      void operator()(const size_type n) const {
        int k=n/NH/NY; 
        int j=(n-k*NH*NY)/NH; 
        int i=(n-k*NH*NY)%NH;
        int l=(k)*NX*NY+(j)*NX+(      i);
        int m=(k)*NX*NY+(j)*NX+(NX-NH+i);
        gl(i,j,k)=f(l); 
        gr(i,j,k)=f(m); 
      }
    }; 
    //---------------------------------------
    struct packghosty{
      GhostYVarType gl, gr; 
      Field1DVarType f; 
      packghosty(Field1DVarType f_, GhostYVarType gl_, GhostYVarType gr_): f(f_), gl(gl_), gr(gr_) {}; 
      KOKKOS_INLINE_FUNCTION
      void operator()(const size_type n) const {
        int k=n/NX/NH; 
        int j=(n-k*NX*NH)/NX; 
        int i=(n-k*NX*NH)%NX;
        int l=(k)*NX*NY+(      j)*NX+(i);
        int m=(k)*NX*NY+(NY-NH+j)*NX+(i);
        gl(i,j,k)=f(l); 
        gr(i,j,k)=f(m); 
      }
    }; 
    //---------------------------------------
    struct packghostz{
      GhostZVarType gl, gr; 
      Field1DVarType f; 
      packghostz(Field1DVarType f_, GhostZVarType gl_, GhostZVarType gr_): f(f_), gl(gl_), gr(gr_) {}; 
      KOKKOS_INLINE_FUNCTION
      void operator()(const size_type n) const {
        int k=n/NX/NY; 
        int j=(n-k*NX*NY)/NX; 
        int i=(n-k*NX*NY)%NX;
        int l=(      k)*NX*NY+(j)*NX+(i);
        int m=(NZ-NH+k)*NX*NY+(j)*NX+(i);
        gl(i,j,k)=f(l); 
        gr(i,j,k)=f(m); 
      }
    }; 
    //---------------------------------------
    struct unpackghostx{
      GhostXVarType gl, gr; 
      StridedFieldVarType f; 
      unpackghostx(StridedFieldVarType f_, GhostXVarType gl_, GhostXVarType gr_): f(f_), gl(gl_), gr(gr_) {}; 
      KOKKOS_INLINE_FUNCTION
      void operator()(const size_type n) const {
        int k=n/NH/NY; 
        int j=(n-k*NH*NY)/NH; 
        int i=(n-k*NH*NY)%NH;
        f(      i,j,k)=gl(i,j,k); 
        f(NX+NH+i,j,k)=gr(i,j,k); 
      }
    }; 
    //---------------------------------------
    struct unpackghosty{
      GhostYVarType gl, gr; 
      StridedFieldVarType f; 
      unpackghosty(StridedFieldVarType f_, GhostYVarType gl_, GhostYVarType gr_): f(f_), gl(gl_), gr(gr_) {}; 
      KOKKOS_INLINE_FUNCTION
      void operator()(const size_type n) const {
        int k=n/NX/NH; 
        int j=(n-k*NX*NH)/NX; 
        int i=(n-k*NX*NH)%NX;
        f(i,      j,k)=gl(i,j,k); 
        f(i,NY+NH+j,k)=gr(i,j,k); 
      }
    }; 
    //---------------------------------------
    struct unpackghostz{
      GhostZVarType gl, gr; 
      StridedFieldVarType f; 
      unpackghostz(StridedFieldVarType f_, GhostZVarType gl_, GhostZVarType gr_): f(f_), gl(gl_), gr(gr_) {}; 
      KOKKOS_INLINE_FUNCTION
      void operator()(const size_type n) const {
        int k=n/NX/NY; 
        int j=(n-k*NX*NY)/NX; 
        int i=(n-k*NX*NY)%NX;
        f(i,j,      k)=gl(i,j,k); 
        f(i,j,NZ+NH+k)=gr(i,j,k); 
      }
    }; 
    //---------------------------------------
};

#endif 
