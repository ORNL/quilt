import Part
from FreeCAD import Base

for s in range(100):
  App.ActiveDocument.Objects[0].ViewObject.Visibility = True

  wires=list()
  shape=FreeCAD.getDocument("Unnamed").Feature.Shape

  loc=0.01*s
  for i in shape.slice(Base.Vector(0,1,0),loc):
    wires.append(i)

  comp=Part.Compound(wires)
  slice=FreeCAD.getDocument("Unnamed").addObject("Part::Feature","Feature_cs")
  slice.Shape=comp
  slice.purgeTouched()
  del slice,comp,wires,shape

  App.ActiveDocument.Objects[0].ViewObject.Visibility = False
  print(s)
  print(loc)

  imgname='/Users/rsf/CodeWork/quilt/examples/stepCAD/test%03d.tif'%s
  Gui.activeDocument().activeView().saveImage(imgname,960,960,'White')

  App.getDocument('Unnamed').removeObject('Feature_cs')
  App.getDocument('Unnamed').recompute()

