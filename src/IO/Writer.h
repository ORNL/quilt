#ifndef WRITER_H
#define WRITER_H

#include <iostream>
#include <fstream>
#include "IO/CollectiveSingleFile.h"
#include "FDM/Yarn.h"
#include "RunParams.h"

template<int NX, int NY, int NZ>
class Writer {

   public:
    static void write_dat(Yarn::ScalarFieldType D, std::string file_dest) {
      CollectiveWriteScalartoSingleFile(file_dest+".dat", NX, NY, NZ, D);
    }
    static void write_vector_dat(Yarn::VectorFieldType D, int NV, std::string file_dest) {
      CollectiveWriteVectortoSingleFile(file_dest+".dat", NX, NY, NZ, NV, D);
    }

    static void write_bov(std::string var_name, std::string file_path, std::string file_name) {
      int px = param.getint("px");
      int py = param.getint("py");
      int pz = param.getint("pz");
      double xl=    grid.x(NX*px)-grid.x(0);
      double yl=    grid.y(NY*py)-grid.y(0);
      double zl=    grid.z(NZ*pz)-grid.z(0);
      if(param.getbool("periodic_x")) xl=grid.x(NX*px-1)-grid.x(0);
      if(param.getbool("periodic_y")) yl=grid.y(NY*py-1)-grid.y(0);
      if(param.getbool("periodic_z")) zl=grid.z(NZ*pz-1)-grid.z(0);
      if(globalcomm.rank()==0) {
      FILE * bovfile = fopen(std::string(file_path+file_name+".bov").c_str(), "w");
      fprintf(bovfile, "DATA_FILE: %s.dat\n",file_name.c_str());
      fprintf(bovfile, "DATA_SIZE: %4d %4d %4d\n", NX*px, NY*py, NZ*pz);
      fprintf(bovfile, "DATA_FORMAT: DOUBLE\n");
      fprintf(bovfile, "VARIABLE: %s\n", var_name.c_str());
      fprintf(bovfile, "BRICK_ORIGIN: %+6.3f %+6.3f %+6.3f\n", grid.x(0),grid.y(0),grid.z(0) );
      fprintf(bovfile, "BRICK_SIZE:   %+6.3f %+6.3f %+6.3f\n", xl       ,yl       ,zl        );
      fclose(bovfile);
      }
    }
    static void write_vector_bov(std::string var_name, int NV, std::string file_path, std::string file_name) {
      int px = param.getint("px");
      int py = param.getint("py");
      int pz = param.getint("pz");
      double xl=    grid.x(NX*px)-grid.x(0);
      double yl=    grid.y(NY*py)-grid.y(0);
      double zl=    grid.z(NZ*pz)-grid.z(0);
      if(param.getbool("periodic_x")) xl=grid.x(NX*px-1)-grid.x(0);
      if(param.getbool("periodic_y")) yl=grid.y(NY*py-1)-grid.y(0);
      if(param.getbool("periodic_z")) zl=grid.z(NZ*pz-1)-grid.z(0);
      if(globalcomm.rank()==0) {
      for(int i=0; i<NV; i++) {
      FILE * bovfile = fopen(std::string(file_path+"COMP_"+std::to_string(i)+"_"+file_name+".bov").c_str(), "w");
      fprintf(bovfile, "DATA_FILE: %s.dat\n",file_name.c_str());
      fprintf(bovfile, "DATA_SIZE: %4d %4d %4d\n", NX*px, NY*py, NZ*pz);
      fprintf(bovfile, "DATA_FORMAT: DOUBLE\n");
      fprintf(bovfile, "VARIABLE: %s\n", std::string(var_name+"_COMP_"+std::to_string(i)).c_str());
      fprintf(bovfile, "BRICK_ORIGIN: %+6.3f %+6.3f %+6.3f\n", grid.x(0),grid.y(0),grid.z(0) );
      fprintf(bovfile, "BRICK_SIZE:   %+6.3f %+6.3f %+6.3f\n", xl       ,yl       ,zl        );
      fprintf(bovfile, "BYTE_OFFSET:  %zu\n"                 , size_t(NX*NY*NZ*px*py*pz*8*i) );
      fclose(bovfile);
      }
      }
    }

    static void write_csv(double simtime, double value, std::string file_path, std::string file_name){
     if(globalcomm.rank()==0) {
      std::ofstream datafile;
      if (simtime==0.0) datafile.open(std::string(file_path+file_name+".csv").c_str(), std::ios::out);
      else              datafile.open(std::string(file_path+file_name+".csv").c_str(), std::ios::app);
      char val[20];
      sprintf(val,"% .5e",value);
      char timeext[20];
      sprintf(timeext,"%.5e", simtime);
      datafile<<std::string(timeext)+", "+std::string(val)+"\n";
      datafile.close();
     }
    }

    static void WriteScalarToFile(Yarn::ScalarFieldType D, std::string name) {
      write_dat(D,std::string("./data/"+name));
      write_bov(name, "./data/", name);
    }

    static void WriteScalarToFile(Yarn::ScalarFieldType D, std::string path, std::string name) {
      write_dat(D,std::string(path+"/"+name));
      write_bov(name, path+"/", name);
    }

    static void WriteScalarToFile(Yarn::ScalarFieldType D, int k, std::string name) {
      char timeext[20];
      sprintf(timeext,"%06d", k);
      std::string timestamp = std::string(timeext);
      std::string destination = "./data/";
      destination+=name;
      destination+=timestamp;
      write_dat(D,destination);
      write_bov(name, "./data/", std::string(name+timestamp));
    }

    static void WriteScalarToFile(Yarn::ScalarFieldType D, double simtime, std::string name) {
      char timeext[20];
      sprintf(timeext,"%.5E", simtime);
      std::string timestamp = std::string(timeext);
      std::string destination = "./data/";
      destination+=name;
      destination+=timestamp;
      write_dat(D,destination);
      write_bov(name, "./data/", std::string(name+timestamp));
    }

    static void WriteScalarToFile(Yarn::ScalarFieldType D, double simtime, std::string path, std::string name) {
      char timeext[20];
      sprintf(timeext,"%.5E", simtime);
      std::string timestamp = std::string(timeext);
      write_dat(D,std::string(path+"/"+name+timestamp));
      write_bov(name, std::string(path+"/"), std::string(name+timestamp));
    }

// Vector
    static void WriteVectorToFile(Yarn::VectorFieldType V, int NV, std::string name) {
      write_vector_dat(V,NV,std::string("./data/"+name));
      write_vector_bov(name, NV, "./data/", name);
    }

    static void WriteVectorToFile(Yarn::VectorFieldType V, int NV, std::string path, std::string name) {
      write_vector_dat(V,NV, std::string(path+"/"+name));
      write_vector_bov(name, NV,path+"/", name);
    }

    static void WriteVectorToFile(Yarn::VectorFieldType V, int NV, int k, std::string name) {
      char timeext[20];
      sprintf(timeext,"%06d", k);
      std::string timestamp = std::string(timeext);
      std::string destination = "./data/";
      destination+=name;
      destination+=timestamp;
      write_vector_dat(V,NV,destination);
      write_vector_bov(name, NV, "./data/", std::string(name+timestamp));
    }

    static void WriteVectorToFile(Yarn::VectorFieldType V, int NV, double simtime, std::string name) {
      char timeext[20];
      sprintf(timeext,"%.5E", simtime);
      std::string timestamp = std::string(timeext);
      std::string destination = "./data/";
      destination+=name;
      destination+=timestamp;
      write_vector_dat(V, NV,destination);
      write_vector_bov(name,NV, "./data/", std::string(name+timestamp));
    }

    static void WriteVectorToFile(Yarn::VectorFieldType V,int NV, double simtime, std::string path, std::string name) {
      char timeext[20];
      sprintf(timeext,"%.5E", simtime);
      std::string timestamp = std::string(timeext);
      write_vector_dat(V, NV,std::string(path+"/"+name+timestamp));
      write_vector_bov(name, NV, std::string(path+"/"), std::string(name+timestamp));
    }

   static void WriteValueToFile(double simtime, double value, std::string path, std::string name) {
      write_csv(simtime, value, std::string(path+"/"), name);
   }

   static void WriteValueToFile(double simtime, double value, std::string name) {
      write_csv(simtime, value, "./data/", name);
   }

};

#endif

