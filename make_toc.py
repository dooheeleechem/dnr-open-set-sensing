import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, FancyArrowPatch
RED,TEAL,INK,GREY="#C94F4A","#4AACB0","#33373B","#8A8A8A"
plt.rcParams.update({"font.family":"sans-serif","font.sans-serif":["Arial","DejaVu Sans"]})
fig,axes=plt.subplots(1,2,figsize=(3.25,1.75),dpi=600)
plt.subplots_adjust(left=0.02,right=0.98,top=0.80,bottom=0.15,wspace=0.14)

def panel(ax,drift,title,col,verdict,U=(7.4,1.5)):
    ax.set_xlim(0,10); ax.set_ylim(0,6); ax.axis("off"); ax.set_facecolor("white")
    ax.add_patch(Circle((2.2,4.0),0.55,facecolor="white",edgecolor=INK,lw=0.9,zorder=3))
    ax.text(2.2,4.0,"K",ha="center",va="center",fontsize=6,color=INK,zorder=4)
    ax.add_patch(Circle((2.2+drift,4.0),0.55,facecolor=col,edgecolor=col,lw=0.9,alpha=0.85,zorder=3))
    ax.text(2.2+drift,4.0,"K\u2032",ha="center",va="center",fontsize=6,color="white",zorder=4)
    ax.add_patch(FancyArrowPatch((2.75,4.0),(1.65+drift,4.0),arrowstyle="-|>",
        mutation_scale=6,lw=1.1,color=col,zorder=2))
    ax.text(2.2+drift/2,4.75,"$d_{\\mathrm{drift}}$",ha="center",fontsize=6,color=col)
    ux,uy=U
    ax.add_patch(Circle((ux,uy),0.55,facecolor="white",edgecolor=GREY,lw=0.9,ls="--",zorder=3))
    ax.text(ux,uy,"U",ha="center",va="center",fontsize=6,color=GREY,zorder=4)
    import math
    dx,dy=ux-2.2,uy-4.0; L=math.hypot(dx,dy); ex,ey=dx/L,dy/L
    ax.add_patch(FancyArrowPatch((2.2+0.6*ex,4.0+0.6*ey),(ux-0.62*ex,uy-0.62*ey),arrowstyle="-|>",
        mutation_scale=6,lw=1.1,color=GREY,ls=(0,(3,2)),zorder=2))
    ax.text(2.2+0.5*dx-0.35,4.0+0.5*dy-0.55,"$d_{\\mathrm{novel}}$",ha="center",fontsize=6,color=GREY)
    ax.text(5,5.62,title,ha="center",fontsize=6.6,color=col,fontweight="bold")
    ax.text(5,0.10,verdict,ha="center",fontsize=5.6,color=INK)

panel(axes[0],2.2,"DNR < 1",TEAL,"lower drift\u2013novelty confusion risk")
panel(axes[1],5.0,"DNR > 1",RED,"higher drift\u2013novelty confusion risk",U=(5.3,1.9))
fig.text(0.5,0.975,"A difficulty axis for open-set chemical sensing",
         ha="center",va="top",fontsize=7.4,color=INK,fontweight="bold")
fig.text(0.5,0.035,"K: known class (source)      K\u2032: same class after drift (target)      U: unknown class",
         ha="center",va="center",fontsize=5.4,color=GREY)
# full canvas, no tight bbox: ACS Sensors TOC is 8.25 x 4.45 cm (3.25 x 1.75 in)
fig.savefig("toc_graphic.png",dpi=600,facecolor="white")
from PIL import Image
w,h=Image.open("toc_graphic.png").size
print(f"saved {w} x {h} px  ({w/600:.3f} x {h/600:.3f} in, ratio {w/h:.3f})")
