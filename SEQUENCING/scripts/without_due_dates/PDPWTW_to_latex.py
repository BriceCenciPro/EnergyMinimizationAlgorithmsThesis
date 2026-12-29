"""Generate a LaTeX pseudocode description of DP_SP2.solve_on_the_fly."""

from pathlib import Path


LATEX_PSEUDOCODE = r"""\begin{algorithm}
\caption{State-based algorithm}
\label{alg:pdpwtw-on-the-fly}
\begin{algorithmic}[1]
\Require Ordered storage requests $\mathcal{S}=(S_1,\ldots,S_n)$
\Require Ordered retrieval requests $\mathcal{R}=(R_1,\ldots,R_m)$
\Ensure Terminal Pareto front $\mathcal{F}$
\State $n\gets|\mathcal{S}|$, $m\gets|\mathcal{R}|$
\State $\Omega\gets\emptyset$
\If{$n=0$ and $m=0$}
    \State \Return $\Omega$
\EndIf
\State $\Omega_{0,0}\gets\{(0,0,0,p_0)\}$
\For{$i \gets 0$ to $n$}
    \For{$j \gets 0$ to $m$}
        \ForAll{states $s \in \Omega_{i,j}$}
            \State Let $(E,t,\Delta,p)\gets s$
            \If{$i<n$}
                \State $(e,\tau_1,\tau_2) \gets
                       \Call{RouteCost}{p,S_{i+1}}$
                \State $w \gets \max(0,a_{i+1}-(t+\tau_1))$
                \State $u \gets t+\tau_1+w$
                \State $v \gets u+\tau_2$
                \If{$u \leq b_{i+1}$}
                    \State $s' \gets
                           (E+e,v,\Delta,\operatorname{dest}(S_{i+1}))$
                    \State \Call{InsertAndPrune}{$\Omega_{i+1,j},s'$}
                \EndIf
            \EndIf
            \If{$j<m$}
                \State $(e,\tau_1,\tau_2) \gets
                       \Call{RouteCost}{p,R_{j+1}}$
                \State $u \gets t+\tau_1$
                \State $v \gets u+\tau_2$
                \State $s' \gets
                       (E+e,v,\Delta+v,\operatorname{dest}(R_{j+1}))$
                \State \Call{InsertAndPrune}{$\Omega_{i,j+1},s'$}
            \EndIf
        \EndFor
    \EndFor
\EndFor
\If{$\Omega_{n,m}=\emptyset$}
    \State \textbf{raise} infeasibility error
\EndIf
\State $\mathcal{F}\gets\Call{ParetoFront}{\Omega_{n,m},(E,\Delta)}$
\State \Return $\mathcal{F}$
\end{algorithmic}
\end{algorithm}
"""


def write_pseudocode(output_path: Path | None = None) -> Path:
    """Write the standalone LaTeX pseudocode beside this script by default."""
    if output_path is None:
        output_path = Path(__file__).with_suffix(".tex")
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(LATEX_PSEUDOCODE, encoding="utf-8")
    return output_path


if __name__ == "__main__":
    print(write_pseudocode())
