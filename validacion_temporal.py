import csv
from time import perf_counter

import numpy as np
import torch
from torch import nn

def dato(x,lib):
    a,b,c = x
    return lib.exp(.28*lib.sin(a+b)+.23*lib.cos(b+c)+.19*lib.sin(2*c-a))

def muestras_espectrales(n,pasos,intervalo,salto=1,offset=0, fase_temporal=0):
    eje = 2*np.pi*np.arange(n)/n
    x,y,z = np.meshgrid(eje,eje,eje,sparse=True,indexing="ij")
    u = dato((x,y,z),np).astype(complex)
    k = np.fft.fftfreq(n,d=1/n)
    k2 = k[:,None,None]**2+k[None,:,None]**2+k[None,None,:]**2
    dt = 1/pasos
    fase = np.exp(-.5j*dt*k2)
    ii = np.arange(offset,n,salto)
    sub = np.ix_(ii,ii,ii)
    xyz = np.stack(np.meshgrid(eje[ii],eje[ii],eje[ii],indexing="ij"),axis=-1).reshape(-1,3)
    puntos, valores = [],[]
    for j in range(1,pasos+1):
        u *= np.exp(-.5j*dt*abs(u)**2)
        u = np.fft.ifftn(fase*np.fft.fftn(u))
        u *= np.exp(-.5j*dt*abs(u)**2)
        if j % intervalo == fase_temporal:
            puntos.append(np.column_stack((xyz,np.full(len(xyz),j*dt))))
            w = u[sub].ravel()
            valores.append(np.stack((w.real,w.imag),axis=1))
    return torch.tensor(np.concatenate(puntos),dtype=torch.float32), torch.tensor(np.asarray(valores),dtype=torch.float32)


class Red(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(13,48), nn.Tanh(), nn.Linear(48,48),
                                 nn.Tanh(), nn.Linear(48,2))

    def forward(self,z):
        x,y,q,t = z.unbind(1)
        fase = torch.stack((x,y,q,2*y,x+q,2*x),dim=1)
        entrada = torch.cat((fase.sin(),fase.cos(),(2*t-1)[:,None]),dim=1)
        base = dato(z[:,:3].T,torch)
        return torch.stack((base,torch.zeros_like(base)),dim=1)+t[:,None]*self.net(entrada)


def grad(f,z):
    return torch.autograd.grad(f.sum(),z,create_graph=True)[0]


def perdida_fisica(red,z):
    z = z.requires_grad_()
    a,b = red(z).unbind(1)
    da,db = grad(a,z),grad(b,z)
    lap_a = sum(grad(da[:,d],z)[:,d] for d in range(3))
    lap_b = sum(grad(db[:,d],z)[:,d] for d in range(3))
    rho = a.square()+b.square()
    return ((-db[:,3]+.5*lap_a-rho*a).square()+
            (da[:,3]+.5*lap_b-rho*b).square()).mean()


def corrida(semilla, metodo, presupuesto=10.):
    torch.manual_seed(semilla)
    red = Red()
    opt = torch.optim.Adam(red.parameters(),lr=.002)
    rng = torch.Generator().manual_seed(semilla+110)
    rng_datos = torch.Generator().manual_seed(semilla+210)
    escala = torch.tensor([2*np.pi,2*np.pi,2*np.pi,1.])
    inicio = perf_counter()
    n_sup,n_fis = 0,0
    segundos_datos = 0.
    if metodo != "pura":
        x,y = muestras_espectrales(16,64,8)
        y = y.reshape(-1,2)
        segundos_datos = perf_counter()-inicio
        fraccion = 1. if metodo == "supervisada" else .25
        while perf_counter()-inicio < fraccion*presupuesto:
            idx = torch.randint(len(x),(192,),generator=rng_datos)
            loss = (red(x[idx])-y[idx]).square().mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            n_sup += 1
        if n_sup == 0:
            raise RuntimeError("Aumente el presupuesto para permitir entrenamiento supervisado.")
    if metodo != "supervisada":
        while perf_counter()-inicio < presupuesto:
            z = torch.rand((128,4),generator=rng)*escala
            loss = perdida_fisica(red,z)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            n_fis += 1
        if n_fis == 0:
            raise RuntimeError("Aumente el presupuesto para permitir entrenamiento físico.")
    return red,dict(semilla=semilla,metodo=metodo,pasos_supervisados=n_sup,
                    pasos_fisica=n_fis,segundos_datos=segundos_datos,
                    segundos=perf_counter()-inicio)


@torch.no_grad()
def evaluar(red,x,ref):
    u = torch.cat([red(p) for p in x.split(4096)]).reshape_as(ref)
    rho, rho_ref = u.square().sum(-1),ref.square().sum(-1)
    rel = lambda a,b: float(torch.linalg.vector_norm(a-b)/torch.linalg.vector_norm(b))
    x0 = x[:ref.shape[1]].clone()
    x0[:,3] = 0
    m0 = dato(x0[:,:3].T,torch).square().mean()
    return dict(E2_Q=rel(u,ref),E2_final=rel(u[-1],ref[-1]),
                E2_densidad=rel(rho,rho_ref),
                deriva_masa_muestreada=float((rho.mean(1)/m0-1).abs().max()))



if __name__ == "__main__":
    from argparse import ArgumentParser
    from pathlib import Path

    parser = ArgumentParser(description="Repite el caso B y evalúa a mitad de las instantáneas.")
    parser.add_argument("--salida", type=Path, default=Path("Validacion_Temporal_Resultados.csv"))
    args = parser.parse_args()

    torch.set_num_threads(1)
    x, ref = muestras_espectrales(48, 256, 32, salto=3, offset=1)
    x_mid, ref_mid = muestras_espectrales(48, 256, 32, salto=3, offset=1, fase_temporal=16)
    assert set(x[:, 3].unique().tolist()).isdisjoint(x_mid[:, 3].unique().tolist())
    metodos = ("pura", "supervisada", "hibrida")
    ordenes = [(0,1,2),(1,2,0),(2,0,1),(2,1,0),(1,0,2)]
    with args.salida.open("x", newline="") as archivo:
        writer = None
        for semilla, orden in zip(range(101, 106), ordenes):
            for indice in orden:
                red, fila = corrida(semilla, metodos[indice])
                fila.update(evaluar(red, x, ref))
                fila["E2_intermedio"] = evaluar(red, x_mid, ref_mid)["E2_Q"]
                if writer is None:
                    writer = csv.DictWriter(archivo, fieldnames=list(fila))
                    writer.writeheader()
                writer.writerow(fila)
                archivo.flush()
                print(fila, flush=True)
