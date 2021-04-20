from __future__ import print_function
from math import radians
import argparse
import csv

import OCC.Core.gp as gp
from OCC.Core.BRepPrimAPI import BRepPrimAPI_MakeSphere, BRepPrimAPI_MakeBox
from OCC.Core.BRepBuilderAPI import BRepBuilderAPI_GTransform, BRepBuilderAPI_Transform
from OCC.Core.TopoDS import TopoDS_Compound
from OCC.Core.BRep import BRep_Builder

from OCC.Core.STEPControl import STEPControl_Writer, STEPControl_AsIs
from OCC.Core.Interface import Interface_Static_SetCVal
from OCC.Core.IFSelect import IFSelect_RetDone
from OCC.Core.StlAPI import StlAPI_Writer
from OCC.Extend.DataExchange import write_stl_file

# ---------------------------------------------------------------------- #
# Read ellipsoid cloud data
# ---------------------------------------------------------------------- #
parser = argparse.ArgumentParser()
parser.add_argument('-i', required=True, help='input cloud file', dest='inputfile')
args = parser.parse_args()
inputfile=args.inputfile
print ("inputfile      is %s" % inputfile)

ellipsoids=[]
with open(inputfile,"r") as p3dfile:
  reader = csv.reader(p3dfile, delimiter=' ', skipinitialspace=True)
  next(reader) # skip first line header
  for row in reader: 
    ellipsoids.append([float(i) for i in row])
p3dfile.close()

#----------------------------------------------------------------------
mygeom = TopoDS_Compound()
aBuilder = BRep_Builder()
aBuilder.MakeCompound(mygeom)

for item in ellipsoids:
  print ('{0:9e}, {1:9e}'.format(item[0], item[1]))
  lx=item[0]
  ly=item[1]
  lz=item[2]
  dx=item[3]
  dy=item[4]
  dz=item[5]
  rx=item[6]
  ry=item[7]
  rz=item[8]

  ellipsoid_3=BRepPrimAPI_MakeSphere(gp.gp_Origin(), 1.0).Shape()
  #Scale by xyz dimensions to make an ellipsoid
  SC=gp.gp_GTrsf()
  SC.SetVectorialPart(gp.gp_Mat(dx, 0, 0, 0, dy, 0, 0, 0, dz))
  ellipsoid_3=BRepBuilderAPI_GTransform(ellipsoid_3, SC).Shape()
  #Rotate
  RX=gp.gp_Trsf()
  RX.SetRotation(gp.gp_OX(), rx)
  RY=gp.gp_Trsf()
  RY.SetRotation(gp.gp_OY(), ry)
  RZ=gp.gp_Trsf()
  RZ.SetRotation(gp.gp_OZ(), rz)
  ellipsoid_3=BRepBuilderAPI_Transform(ellipsoid_3, RX*RY*RZ, False).Shape()
  #Translate
  TR=gp.gp_Trsf()
  TR.SetTranslation(gp.gp_Vec(lx, ly, lz))
  ellipsoid_3=BRepBuilderAPI_Transform(ellipsoid_3, TR, False).Shape()
  aBuilder.Add(mygeom, ellipsoid_3)
#----------------------------------------------------------------------

# initialize the STEP exporter
step_writer = STEPControl_Writer()
Interface_Static_SetCVal("write.step.schema", "AP203")
step_writer.Transfer(mygeom, STEPControl_AsIs)
status = step_writer.Write("mygeom.stp")
if status != IFSelect_RetDone:
	raise AssertionError("load failed")

#Write to STL file
#write_stl_file(mygeom, "mygeom.stl")
#write_stl_file(mygeom, "mygeom_hi.stl", mode="binary", linear_deflection=0.02, angular_deflection=0.1)
#if status != IFSelect_RetDone:
#	raise AssertionError("load failed")
