#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Figura CO2/H-ZSM-5 (duas temperaturas), versoes em portugues e ingles, com os
DADOS EMBUTIDOS (nao depende de nenhum arquivo externo).

Gera:  fig_hzsm5.pdf / fig_hzsm5.png       (portugues)
        fig_hzsm5_en.pdf / fig_hzsm5_en.png (ingles)

Notacao das figuras:  p = pressao,  ñ = cobertura  (tilde para nao confundir
com o expoente n de Freundlich, 1/n).

Tres paineis:
 (a) isotermas em log-log: lei de potencia de Freundlich  ñ ∝ p^(1/n).
     E0(iso) = RT/β, com R^2 e erro (só aleatório: a escala de n,p CANCELA na
     derivada logaritmica).
 (b) calorimetria: q_st linear em ln ñ (cauda exponencial, Gumbel).
     inclinacao = E0(cal); barras = ±2% (precisao do calor, Dunne).
 (c) consiliencia: E0(iso) e E0(cal) vs topo da janela; barras = erro do ajuste
     combinado — aleatório (±1σ) ⊕ escala do instrumento (±2% do calor; na
     isoterma a escala cancela, restando só o aleatório).

Dados: Dunne et al., Langmuir 12 (1996) 5896 (Parte 2), CO2/H-ZSM-5.
  T19 = 23,9 °C (297,05 K, Tabela 19);  T20 = 22,5 °C (295,65 K, Tabela 20).
  Cada ponto = (p [Torr], ñ [mmol/g], q_st [kJ/mol]).
"""
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import rcParams

# ----------------------------------------------------------------------------
# DADOS EMBUTIDOS  — (pressao Torr, cobertura mmol/g, calor isosterico kJ/mol)
# ----------------------------------------------------------------------------
DATA = {
 "T19": dict(T=297.05, pts=[
    (4.13,   0.0691, 35.68), (11.59,  0.1580, 32.56), (23.27,  0.2652, 31.40),
    (37.42,  0.3683, 30.54), (54.90,  0.4736, 29.79), (73.49,  0.5703, 29.04),
    (94.47,  0.6656, 28.70), (121.75, 0.7747, 28.58), (151.07, 0.8784, 28.29),
    (188.95, 0.9961, 28.23), (230.47, 1.1086, 28.18), (277.89, 1.2204, 28.17),
    (334.52, 1.3357, 28.11), (395.56, 1.4430, 28.32), (462.44, 1.5446, 28.48),
    (532.90, 1.6378, 28.19), (606.60, 1.7234, 27.99), (685.41, 1.8045, 27.81),
    (767.63, 1.8803, 27.17),
 ]),
 "T20": dict(T=295.65, pts=[
    (2.37,   0.0469, 36.23), (5.40,   0.0921, 32.64), (10.72,  0.1581, 32.26),
    (17.13,  0.2242, 31.14), (27.08,  0.3093, 30.65), (42.17,  0.4159, 29.74),
    (59.06,  0.5162, 29.05), (82.21,  0.6332, 28.48), (107.73, 0.7448, 28.34),
    (140.95, 0.8705, 28.06),
 ]),
}

# ----------------------------------------------------------------------------
R    = 8.314e-3     # kJ/mol/K
NWIN = 0.68         # topo da janela de baixa cobertura (mmol/g)
SCALE_Q = 0.02      # erro de escala do calor isosterico (±2%, Dunne)
C19="#b2182b"; C20="#2166ac"; ORA="#ef8a62"          # cores
rcParams.update({"font.size":12,"axes.spines.top":False,"axes.spines.right":False,
                 "figure.dpi":150,"savefig.bbox":"tight","font.family":"serif"})

def arrs(d):
    a=np.array(d["pts"])
    return a[:,0], a[:,1], a[:,2]        # p, ñ, q

def linfit(x, y):
    """Ajuste y = a x + b. Retorna (a, se_a, R2, b)."""
    m=len(x); A=np.vstack([x,np.ones(m)]).T
    (a,b),_,_,_=np.linalg.lstsq(A,y,rcond=None)
    yh=a*x+b; sse=np.sum((y-yh)**2); Sxx=np.sum((x-x.mean())**2)
    se=np.sqrt(sse/(m-2)/Sxx); R2=1-sse/np.sum((y-y.mean())**2)
    return a, se, R2, b

# rotulos por idioma
TXT={
 "pt":dict(dec=",",
   ta="(a) Isotermas: lei de potência de Freundlich\n$\\tilde{n}\\propto p^{\\,1/n}$ (símbolos vazados = fora da janela)",
   xa="pressão  $p$  (Torr)", ya="cobertura  $\\tilde{n}$  (mmol/g)",
   tb="(b) Calorimetria: $q_{st}$ linear em $\\ln\\tilde{n}$\n(barras $=\\pm2\\%$, precisão de Dunne)",
   xb="cobertura  $\\tilde{n}$  (mmol/g)", yb="calor isostérico  $q_{st}$  (kJ/mol)",
   tc="(c) Consiliência (barras: aleatório $\\oplus$ escala)\nisoterma × calorimetria",
   xc="topo da janela  $\\tilde{n}_{\\max}$  (mmol/g)", yc="$E_0$  (kJ/mol)",
   iso="isoterma", cal="calorimetria",
   noisy="ponto ruidoso\n(22,5 °C, baixa cob.)", e0="$E_0\\approx3$ kJ/mol",
   bigbar="barra maior = ajuste\ncalorimétrico ruidoso\n(22,5 °C)"),
 "en":dict(dec=".",
   ta="(a) Isotherms: Freundlich power law\n$\\tilde{n}\\propto p^{\\,1/n}$ (open symbols = outside window)",
   xa="pressure  $p$  (Torr)", ya="coverage  $\\tilde{n}$  (mmol/g)",
   tb="(b) Calorimetry: $q_{st}$ linear in $\\ln\\tilde{n}$\n(bars $=\\pm2\\%$, Dunne's accuracy)",
   xb="coverage  $\\tilde{n}$  (mmol/g)", yb="isosteric heat  $q_{st}$  (kJ/mol)",
   tc="(c) Consilience (bars: random $\\oplus$ scale)\nisotherm vs calorimetry",
   xc="window top  $\\tilde{n}_{\\max}$  (mmol/g)", yc="$E_0$  (kJ/mol)",
   iso="isotherm", cal="calorimetry",
   noisy="noisy point\n(22.5 °C, low cov.)", e0="$E_0\\approx3$ kJ/mol",
   bigbar="larger bar = noisy\ncalorimetric fit\n(22.5 °C)"),
}
def num(v, dec, nd=2):
    return f"{v:.{nd}f}".replace(".", dec)

def build(lang):
    L=TXT[lang]; d_=L["dec"]
    fig,(axA,axB,axC)=plt.subplots(1,3,figsize=(16.2,5.2))
    series=[("T19",C19,"23,9 °C"),("T20",C20,"22,5 °C")]

    # (a) isotermas: lei de potencia de Freundlich  ñ ∝ p^(1/n)
    for key,c,lab in series:
        d=DATA[key]; RT=R*d["T"]; p,nn,q=arrs(d); w=nn<=NWIN
        beta,se_b,R2,lnK=linfit(np.log(p[w]),np.log(nn[w])); E0=RT/beta; se=RT*se_b/beta**2
        labT=lab if lang=="pt" else lab.replace(",",".")
        axA.loglog(p[~w],nn[~w],"o",mfc="none",mec=c,ms=6,alpha=0.5)
        axA.loglog(p[w],nn[w],"o",color=c,ms=6,
                   label=f"{labT}: $E_0$={num(E0,d_)}±{num(se,d_)} ($R^2$={num(R2,d_,3)})")
        pf=np.array([p[w].min(),p[w].max()]); axA.loglog(pf,np.exp(lnK)*pf**beta,"-",color=c,lw=1.7)
    axA.set_xlabel(L["xa"]);axA.set_ylabel(L["ya"]);axA.set_title(L["ta"],fontsize=11.2)
    axA.legend(fontsize=9.2,loc="upper left");axA.grid(alpha=0.25,which="both")

    # (b) calorimetria: q_st linear em ln ñ ; barras = ±2% por ponto
    for key,c,lab in series:
        d=DATA[key]; p,nn,q=arrs(d); w=nn<=NWIN
        sl,se_s,R2,b0=linfit(np.log(nn[w]),q[w]); E0h=-sl
        labT=lab if lang=="pt" else lab.replace(",",".")
        tot=np.hypot(se_s,SCALE_Q*E0h)
        axB.errorbar(nn[w],q[w],yerr=SCALE_Q*q[w],fmt="o",color=c,ms=6,elinewidth=1,capsize=2,
                     label=f"{labT}: $E_0$={num(E0h,d_)}±{num(tot,d_)} ($R^2$={num(R2,d_,3)})")
        axB.errorbar(nn[~w],q[~w],yerr=SCALE_Q*q[~w],fmt="o",mfc="none",mec=c,ecolor=c,ms=6,
                     elinewidth=0.8,capsize=2,alpha=0.5)
        nf=np.array([nn[w].min(),nn[w].max()]); axB.plot(nf,b0+sl*np.log(nf),"-",color=c,lw=1.7)
    axB.set_xscale("log")
    axB.annotate(L["noisy"],xy=(0.050,35.9),xytext=(0.150,33.9),fontsize=9.0,color=C20,ha="left",
                 arrowprops=dict(arrowstyle="->",color=C20,lw=0.9))
    axB.set_xlabel(L["xb"]);axB.set_ylabel(L["yb"]);axB.set_title(L["tb"],fontsize=11.2)
    axB.legend(fontsize=9.2,loc="upper right");axB.grid(alpha=0.25,which="both")

    # (c) consiliencia: erro combinado aleatorio (⊕) escala (só no calor)
    wins=np.array([0.40,0.48,0.58,0.68])
    for key,c,lab in series:
        d=DATA[key]; RT=R*d["T"]; p,nn,q=arrs(d); Ei=[];Ei_e=[];Eh=[];Eh_e=[]
        for nmx in wins:
            w=nn<=nmx
            b,se_b,_,_=linfit(np.log(p[w]),np.log(nn[w])); Ei.append(RT/b); Ei_e.append(RT*se_b/b**2)   # escala cancela
            s,se_s,_,_=linfit(np.log(nn[w]),q[w]);          Eh.append(-s);   Eh_e.append(np.hypot(se_s,SCALE_Q*(-s)))
        labT=lab if lang=="pt" else lab.replace(",",".")
        axC.errorbar(wins,Ei,yerr=Ei_e,fmt="s-",color=c,ms=5,elinewidth=1,capsize=2.5,label=f"{labT}: {L['iso']}")
        axC.errorbar(wins+0.004,Eh,yerr=Eh_e,fmt="o--",color=c,ms=5,mfc="white",elinewidth=1,capsize=2.5,label=f"{labT}: {L['cal']}")
    axC.axhspan(2.7,3.4,color=ORA,alpha=0.15,zorder=0)
    axC.text(0.395,3.60,L["e0"],fontsize=9.8,color="#b5651d")
    axC.annotate(L["bigbar"],xy=(0.40,2.30),xytext=(0.485,1.95),fontsize=9.0,color=C20,
                 arrowprops=dict(arrowstyle="->",color=C20,lw=0.9))
    axC.set_xlabel(L["xc"]);axC.set_ylabel(L["yc"]);axC.set_title(L["tc"],fontsize=11.2)
    axC.legend(fontsize=8.8,loc="upper right",ncol=1);axC.set_ylim(1.7,4.0);axC.grid(alpha=0.25)

    fig.tight_layout()
    suf="" if lang=="pt" else "_en"
    fig.savefig(f"fig_hzsm5{suf}.pdf"); fig.savefig(f"fig_hzsm5{suf}.png",dpi=200); plt.close(fig)
    print(f"gerado: fig_hzsm5{suf}.pdf / fig_hzsm5{suf}.png")

if __name__=="__main__":
    build("pt")
    build("en")
