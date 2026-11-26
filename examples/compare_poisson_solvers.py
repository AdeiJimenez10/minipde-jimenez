import numpy as np
import matplotlib.pyplot as plt
from minipde import uniform_grid, assemble_poisson_1d, solve_linear_system, max_error, observed_order

def source(x): return np.pi**2*np.sin(np.pi*x)
def exact(x): return np.sin(np.pi*x)

def main():
    #methods=['sparse_direct','thomas','jacobi','gauss_seidel']
    methods=['sparse_direct','thomas','jacobi']
    mesh_sizes=(41,81,161)
    hs=[]; errors={m:[] for m in methods}
    residual_histories={m:[] for m in methods}

    print("Estudio de sensibilidad de malla")
    print(f"{'N':>5s} {'h':>12s} {'método':16s} {'iter':>7s} {'residuo':>12s} {'error':>12s} {'tiempo(s)':>12s}")
    for n in mesh_sizes:
        x=uniform_grid(0,1,n)
        h=x[1]-x[0]
        hs.append(h)
        A,b=assemble_poisson_1d(x,source,sparse=True)
        for m in methods:
            r=solve_linear_system(A,b,method=m,tol=1e-9,maxiter=20000)
            error=max_error(r.x,exact(x))
            errors[m].append(error)
            residual_histories[m]=r.residual_history
            print(f"{n:5d} {h:12.3e} {m:16s} {r.iterations:7d} {r.residual_history[-1]:12.3e} {error:12.3e} {r.elapsed:12.3e}")

    print("\nOrden observado de malla")
    print(f"{'método':16s} {'41 -> 81':>12s} {'81 -> 161':>12s}")
    for m in methods:
        orders=observed_order(hs,errors[m])
        print(f"{m:16s} {orders[0]:12.3f} {orders[1]:12.3f}")

    fig,(ax_error,ax_residual)=plt.subplots(1,2,figsize=(12,5))
    for m in methods:
        ax_error.loglog(hs,errors[m],marker='o',label=m)
    ax_error.set_xlabel('h'); ax_error.set_ylabel('Error máximo')
    ax_error.set_title('Convergencia por método'); ax_error.grid(True,which='both'); ax_error.legend()

    for m in methods:
        if len(residual_histories[m])>1:
            ax_residual.semilogy(residual_histories[m],label=m)
    ax_residual.set_xlabel('Iteración'); ax_residual.set_ylabel('Residuo relativo')
    ax_residual.set_title(f'Residuo para N = {mesh_sizes[-1]}')
    ax_residual.grid(True); ax_residual.legend()
    plt.tight_layout(); plt.show()
if __name__=='__main__': main()
