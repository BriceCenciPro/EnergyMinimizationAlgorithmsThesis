"""Generate LaTeX pseudocode for SP2.solve_SP2_with_completion_time."""

from pathlib import Path


LATEX_PSEUDOCODE = r"""\begin{algorithm}
\caption{GHPC: SP2 completion-time heuristic}
\label{alg:ghpc}
\begin{algorithmic}[1]
\Require SP2 solution $SP2^\star$, SP3 solution $SP3^\star$
\Ensure Updated SP2 solution satisfying the target, if reachable; otherwise,
        the best observed completion-time solution
\Function{solve\_SP2\_with\_completion\_time}{$SP2^\star,SP3^\star$}
\If{$T_{\mathrm{target}}$ is not finite or $T_{\mathrm{target}}<0$}
    \State \textbf{raise} invalid-target error
\EndIf
\ForAll{tiers $t$}
    \State $\mathcal{P}_{t}\gets$ constructed plans for tier $t$,
           excluding the active first plan
\EndFor
\State $T\gets\Call{SimulateMakespan}{SP2^\star,SP3^\star}$
\State $T_{\mathrm{best}}\gets T$
\State $SP2_{\mathrm{best}}^\star\gets\Call{Snapshot}{SP2^\star}$
\While{$T>T_{\mathrm{target}}$}
    \State $t^\star\gets\textsc{None}$
    \State $\Delta^\star\gets-\infty$
    \ForAll{nonempty subsets $B$ of $SP3^\star$}
        \State $r_{\min}\gets\arg\min_{r\in B} r.\text{drop}_{SP2}$
        \State $r_{\max}\gets\arg\max_{r\in B} r.\text{drop}_{SP2}$
        \State $t\gets\Call{InitialTier}{r_{\max}}$
        \State $\Delta\gets r_{\max}.\text{drop}_{SP2}
                       -r_{\min}.\text{drop}_{SP2}$
        \If{$\mathcal{P}_{t}\neq\emptyset$ and $\Delta>\Delta^\star$}
            \State $t^\star\gets t$
            \State $\Delta^\star\gets\Delta$
        \EndIf
    \EndFor
    \If{$t^\star=\textsc{None}$}
        \State $t^\star\gets
               \Call{FirstTierWithRemainingPlans}{\mathcal{P}}$
    \EndIf
    \If{$t^\star=\textsc{None}$}
        \State \Call{Restore}{$SP2^\star,SP2_{\mathrm{best}}^\star$}
        \State \Call{SimulateMakespan}{SP2^\star,SP3^\star}
        \State \Return $SP2^\star$
    \EndIf
    \State $P\gets\Call{PopFirst}{\mathcal{P}_{t^\star}}$
    \State \Call{InstallPlan}{$SP2^\star,t^\star,P$}
    \State $T\gets\Call{SimulateMakespan}{SP2^\star,SP3^\star}$
    \If{$T<T_{\mathrm{best}}$}
        \State $T_{\mathrm{best}}\gets T$
        \State $SP2_{\mathrm{best}}^\star\gets\Call{Snapshot}{SP2^\star}$
    \EndIf
\EndWhile
\State \Return $SP2^\star$
\EndFunction
\end{algorithmic}
\end{algorithm}
"""


def write_pseudocode(output_path: Path | None = None) -> Path:
    """Write the algorithm-only LaTeX snippet beside this script by default."""
    if output_path is None:
        output_path = Path(__file__).with_suffix(".tex")
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(LATEX_PSEUDOCODE, encoding="utf-8")
    return output_path


if __name__ == "__main__":
    print(write_pseudocode())
