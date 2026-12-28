"""Shaded view of the assembly with VTK (off screen)."""
import sys, pathlib
ROOT = pathlib.Path(__file__).resolve().parents[1]; sys.path[:0] = [str(ROOT), str(ROOT/"cad")]
from arm import *
import vtk
def actor(w, rgb, op=1.0):
    v, t = w.val().tessellate(0.15, 0.2) if w.solids().size() == 1 else cq.Compound.makeCompound(w.solids().vals()).tessellate(0.15, 0.2)
    P = vtk.vtkPoints(); [P.InsertNextPoint(*p.toTuple()) for p in v]; C = vtk.vtkCellArray()
    for f in t: C.InsertNextCell(3); [C.InsertCellPoint(i) for i in f]
    d = vtk.vtkPolyData(); d.SetPoints(P); d.SetPolys(C); n = vtk.vtkPolyDataNormals(); n.SetInputData(d); n.SetFeatureAngle(30); n.SplittingOn()
    e = vtk.vtkFeatureEdges(); e.SetInputData(d); c = vtk.vtkCleanPolyData(); c.SetInputData(d); e.SetInputConnection(c.GetOutputPort()); e.SetFeatureAngle(30); e.BoundaryEdgesOff(); e.ColoringOff()
    out = []
    for src, col, o in ((n, rgb, op), (e, (.12, .16, .2), op)):
        m = vtk.vtkPolyDataMapper(); m.SetInputConnection(src.GetOutputPort()); m.ScalarVisibilityOff(); a = vtk.vtkActor(); a.SetMapper(m); a.GetProperty().SetColor(*col); a.GetProperty().SetOpacity(o)
        if col is not rgb: a.GetProperty().SetLineWidth(1.6)
        else: a.GetProperty().SetAmbient(.35); a.GetProperty().SetDiffuse(.7)
        out.append(a)
    return out
def render(items, path, cam=((760, -900, 560), (150, 0, 120), 24), size=(1500, 1150), bg=(1, 1, 1)):
    r = vtk.vtkRenderer(); r.SetBackground(*bg)
    for w, c, o in items: [r.AddActor(a) for a in actor(w, c, o)]
    k = vtk.vtkLightKit(); k.AddLightsToRenderer(r); c = r.GetActiveCamera(); c.SetPosition(*cam[0]); c.SetFocalPoint(*cam[1]); c.SetViewUp(0, 0, 1); c.SetViewAngle(cam[2]); r.ResetCameraClippingRange()
    W = vtk.vtkRenderWindow(); W.SetOffScreenRendering(1); W.SetMultiSamples(8); W.SetSize(*size); W.AddRenderer(r); W.Render()
    f = vtk.vtkWindowToImageFilter(); f.SetInput(W); f.ReadFrontBufferOff(); f.Update(); o = vtk.vtkPNGWriter(); o.SetFileName(str(path)); o.SetInputConnection(f.GetOutputPort()); o.Write()
if __name__ == "__main__":
    p = POSES["pick_300"]; q = POSES["place_180_yaw60"]
    tbl = (box(-160, 400, -200, 300, -6, 0), (.95, .92, .87), 1.0)
    render([tbl]+[(w, COL[k], 1.0) for w, g, k in build(0, *p["q"], part_at=p["part"]).values()], ROOT/"drawings/cad_pick.png")
    render([tbl]+[(w, COL[k], 1.0) for w, g, k in build(60, *q["q"], part_at=q["part"]).values()], ROOT/"drawings/cad_place.png", cam=((900, -760, 620), (90, 60, 130), 24))
