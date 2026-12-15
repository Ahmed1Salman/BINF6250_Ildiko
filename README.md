# Option A: Profile hidden Markov models

# Introduction
A profile hidden Markov model describes a family of related sequences position by position. Each conserved column of a multiple sequence alignment becomes a match state with its own emission probabilities, and insert and delete states let a new sequence carry extra letters or skip positions. Since every position is scored separately, the model can recognise family members that share only a few conserved residues.

For this project we built a profile HMM from a multiple sequence alignment and used it to score new sequences. Our `ProfileHMM` class reads an aligned FASTA file, sorts the alignment columns into match and insert columns, labels every training sequence with its path through the model, and estimates emission and transition probabilities from those counts with pseudocounts. It scores new sequences with a forward algorithm and finds their most likely path with a Viterbi algorithm. Both algorithms handle the silent delete states and the end state and work in log space. A sequence is called a family member when its log-odds score against a uniform background model is above zero.

ProfileHMM inherits from the `HMM` class in the provided starter file HMM.py. The inherited algorithms are left unchanged, and the profile-aware algorithms are added as new methods. Decision 8 in the Decisions Log below explains this choice.

We trained one model on each training alignment. The motif1 alignment has four sequences and gives a model with three match states. The motif2 alignment has five sequences and gives a model with six match states. We scored the six test sequences, three positives and three negatives, against the motif1 model and used the motif2 model as a comparison.

The class is in profile_HMM.py. The demo notebook project11.ipynb tests each method against values we worked out by hand and then scores the test sequences.

[NOTE FOR US:  Status update before submitting, add which parts were completed and which weren't]

# Decisions
Building the model meant making choices that the instructions either left open or described in ways that conflict with each other or with the readings. We worked through these before writing any pseudocode and recorded each one in a Decision Log. Four decisions resolve contradictions in the materials, four fill in values the instructions leave to us, and four cover things the code needs that the instructions do not mention. Baum-Welch retraining is optional in the instructions and we deferred it due to the enormity of the project. The pseudocode below refers to these decisions by number.

```
Decisions Log
1. Tie rule for exactly 50% gaps	
Follow the instructions (at least half gaps means insert), and note in the README that the tie never comes up in our data


2. Which insert state an insert column belongs to	
An insert column goes to the insert state of the match column just before it. In motif1, cols 3–4 follow M2, so they're I2. An insert column before the first match column would be I0. One after the last match column would be I_L. Neither happens in our data, but the code should handle both.


3. State list and state names	
Use 3L+3 states, per Durbin p.152. The instructions say 3L+2, but their own list of states adds up to 3L+3.
Begin is named "M0" and End is named "M{L+1}", which is the naming Durbin and the instructions both use.
Include I0. The instructions' example data structure leaves I0 out of the state list but then uses it in the transitions, so leaving it out would be a bug.
Keep the states in a list, like ["M0", "I0", "M1", "D1", "I1", …] and never glue them into one string.
For motif1 that's 12 states, and for motif2 it's 21.


4. Which arrows are allowed	
Following the instructions, each state has at most three arrows leaving it.
From                  Allowed arrows
Begin (M0)            M1, I0, D1
M_i                   M_{i+1}, I_i, D_{i+1}
I_i (including I0)    I_i itself, M_{i+1}, D_{i+1}
D_i                   D_{i+1}, M_{i+1}, I_i

At the last position (i = L) there's no M_{L+1} except End, and no D_{L+1}, so:
- M_L goes to End or I_L
- I_L goes to I_L or End
- D_L goes to End or I_L
Use exactly this set. That includes D→I and I→D, which the dashboard diagram leaves out. Durbin Fig 5.7 counts D→I, and the instructions list both, so the dashboard is the odd one out. Every arrow not in this table is forbidden.


5. Emission pseudocount for match states	
Use the instructions' formula with b = 1: e_M(a) = (count + 1) / (total + 20)
The alphabet is the 20 standard amino acids, ACDEFGHIKLMNPQRSTVWY.
Worked example for M1, which saw V 3 times and I once (4 letters in total):
- V gives (3+1)/(4+20) = 4/24 ≈ 0.167
- I gives (1+1)/24 ≈ 0.083
- Each of the other 18 letters gives 1/24 ≈ 0.042
The tutorial's default of 1e-100 is so small it might as well be zero. Then any unseen letter at a match position would make a sequence almost impossible. b = 1 is what Durbin uses (Laplace's rule, p.106 and p.115).


6. Emissions for insert states (background)
The instructions say insert states share a background distribution, but not which one. There are two options.
- Uniform, 1/20 for every letter
- Letter frequencies counted from the training sequences
We chose uniform and there are two reasons:
- We have only 4-5 sequences, so the coutned frequencies would be noisy.
- If the null model in decision 10 also uses uniform 1/20, an inserted letter scores exactly 0 in log-odds. The model then neither rewards nor penalises the actual letters in an insertion, only the insertion itself through its transitions. Durbin p.106 makes this point.
The A and D that seq4 put into I2 won't affect I2's emissions. They still count toward I2's transitions.


7. Transition pseudocount, and whether forbidden arrows are 0	
Use α = 1, added only to allowed arrows. Forbidden arrows stay at 0.
Worked examples from our Phase 1 counts:
- M1 used M1→M2 3 times, M1→D2 once and M1→I1 never. That gives (3+1)/(4+3) = 4/7, (1+1)/7 = 2/7, and (0+1)/7 = 1/7.
- D2 used D2→M3 once, and D2→D3 and D2→I2 never. That gives 2/4, 1/4 and 1/4.
The instructions say all probabilities should be "non-zero". 
- We read that as all allowed probabilities. If we gave forbidden arrows a pseudocount too (as Project 10's m_step and HMM.py's baum_welch do), the model would gain jumps like M1→M3 that a profile HMM doesn't have
- Durbin p.68 notes that zero transitions stay zero
The 0s for forbidden arrows do cause one practical problem: log(0) in Viterbi. 
- That's part of decisions 8 and 9.


8. How we use the base class, given the no-modification rule
The instructions pull in two directions. The goals say to adapt the base methods (forward, viterbi, etc). The integration section says inherited methods must be used without modification to their internal logic. We know the base methods can't run a profile HMM as they are. They have no silent states, no End, and only single-character state names.
There are two realistic options.

Option A. Add profile-aware methods next to the base ones and leave the base untouched
- ProfileHMM inherits from the base class and adds new methods, like `profile_forward()` and `profile_viterbi()`
- These follow Durbin's profile HMM equations on p.153. They handle D states at the same position and include the End transition
- The inherited `forward()`, `viterbi()` and the rest stay exactly as written. We never change them, so the no-modification rule holds
- The base class is used for what works: the parameter `dicts` and `to_json` for the export
- Cons: we write two algorithms ourselves, and the README has to explain why the inherited ones aren't used for scoring.

Option B. Convert the profile HMM into an ordinary HMM that the base methods can run unchanged
- Remove the D states by folding every skip into a direct arrow. For example, M1→D2→M3 becomes a direct M1→M3 arrow with the product of the probabilities.
- Give each state a one-character code so the string-gluing in line 218 doesn't matter.
- Add a special final letter that only End can emit, so the base forward includes the End transition.
- Cons: the conversion is fiddly and hard to explain. The Viterbi path no longer shows D states, so we would have to rebuild them afterwards.

We chose Option A. It satisfies the no-modification rule, because nothing inherited gets changed. It's also the textbook algorithm, so it's easier to test against our Phase 1 hand counts. B satisfies a stricter reading of "adapt", but costs far more time.
ProfileHMM replaces the parent's `init` and the parameter checks (setters), because they reject silent D states and multi-character state names. The five inherited algorithms stay untouched.


9. Log space	
Our new methods work in natural-log space
We use `np.logaddexp` for the sums in Forward, the same tool as in our forward_backward.py
Forbidden arrows become `−inf` instead of raising log(0) warnings
Durbin p.78 notes that scaling doesn't work well when there are many silent states, which is one more reason to use logs


10. Scoring: log-odds against a null model	
The main score is log-odds: log P(x | model) − log P(x | null). P(x | model) comes from our `profile_forward()`, which sums over all paths
The null model is uniform: every letter has probability 1/20, so log P(x | null) = length × log(1/20)
We also report the Viterbi path and its log-odds, because the instructions ask for both
Durbin p.112 shows log-odds separates family members from non-members much better than raw likelihood


11. Threshold for calling a sequence positive or negative, set without looking at the test results	
A sequence is called positive if its log-odds is above 0, meaning the model explains it better than random letters do. Otherwise it's negative
We fixed this before running anything. If we picked it after seeing the test scores, we'd be tuning on the test set, and the result wouldn't count as evidence
Whatever comes out, we report it, including any misses


12. Which model the test file is for	
The positives (VGQDH, VGEDH, IALDN) are 5 letters long and look like motif1 (V/I first, a G/A/E second, N/H/D last). So the main evaluation is all 6 test sequences against the motif1 model
We also build and export the motif2 model. As a sanity check in the demo, we score the same 6 sequences against it and expect the motif1 positives to score lower there


13. Baum-Welch:  defer 
```

# Pseudocode

profile_HMM.py Pseudocode
```
# The order of the methods is the order the data flows through them:
# read_msa() → __init__() → classify_columns() → build_states() → allowed_transitions() → label_paths() → count_paths() → 
#       → estimate_emissions() / estimate_transitions() → profile_forward() / profile_viterbi() → log_odds() → classify() → export_json()

# If the ujson package isn't installed, to_json() ignores precision and always rounds to 2 significant digits

from HMM import HMM, to_json   # starter file (decision 8)
import numpy as np

AMINO_ACIDS = "ACDEFGHIKLMNPQRSTVWY"   # 20 letters (decision 5)


def read_msa(path: str) -> dict[str, str]:
    """Read an aligned FASTA file into {name: aligned_sequence}.

    Args:
        path (str): path to a FASTA file (training MSA or test sequences)

    Returns:
        dict[str, str]: sequence name -> sequence, gaps kept as '-'

    Examples:
        >>> read_msa("phmm_train_motif1.fasta")["seq2"]
        'V---N'
    """
  
    records = {}  # will hold name -> aligned sequence
    name = None  # the name of the sequence currently being read
    for line in open(path):  # go through the file one line at a time
        line = line.strip()  # remove the newline at the end
        if line.startswith(">"):  # a header line starts a new sequence
            name = line[1:]  # drop the > sign to get the name, for example seq2
            records[name] = ""  # start an empty sequence for this name
        elif line:  # any other non-empty line is sequence text
            records[name] += line.upper()  # add it on, in case one sequence spans several lines
    return records  # for motif1 this is {"seq1": "VG--H", "seq2": "V---N", ...}
    ...

class ProfileHMM(HMM):
    """Profile HMM built from a multiple sequence alignment.

    Inherits from HMM (HMM.py). The five inherited algorithms are not changed.
    __init__ and the parameter setters are replaced (decision 8).
    """

    def __init__(self, msa: dict[str, str], pseudo_emit: float = 1.0,
                 pseudo_trans: float = 1.0, alphabet: str = AMINO_ACIDS) -> None:
        """Build the topology and estimate all parameters from the MSA.

        Args:
            msa (dict[str, str]): output of read_msa()
            pseudo_emit (float): b for match emissions (decision 5)
            pseudo_trans (float): alpha for allowed transitions (decision 7)
            alphabet (str): emission alphabet

        Examples:
            >>> phmm = ProfileHMM(read_msa("phmm_train_motif1.fasta"))
            >>> phmm.L
            3
        """

        # does not call super().__init__() because the parent's setters reject our model, decision 8
        self.msa = msa  # the training alignment from read_msa()
        self.pseudo_emit = pseudo_emit  # b = 1, decision 5
        self.pseudo_trans = pseudo_trans  # alpha = 1, decision 7
        self.alphabet = alphabet  # the 20 amino acids, the parent's alphabet setter works fine here
        self._precision = 3  # used by print() through HMM.py's __str__()
        self.L = sum(self.classify_columns())  # number of match columns, 3 for motif1
        self.hidden_states = self.build_states()  # 12 names for motif1, uses our replaced setter
        self.allowed = self.allowed_transitions()  # which arrows each state may use
        emit_counts, trans_counts = self.count_paths()  # the Phase 1 count tables
        init = {s: 0.0 for s in self.hidden_states}  # every state starts at 0
        init["M0"] = 1.0  # every path starts at Begin
        self.init_probs = init  # assigned once, so the setter sees a dict that sums to 1
        self.emit_probs = self.estimate_emissions(emit_counts)  # decisions 5 and 6
        self.trans_probs = self.estimate_transitions(trans_counts)  # decision 7
        ...

    # replaced setters, decision 8
    @property
    def hidden_states(self) -> list[str]:
        return self._hidden_states

    @hidden_states.setter
    def hidden_states(self, states: list[str]) -> None:
        if not isinstance(states, list):  # we always pass a list of names
            raise TypeError("hidden_states must be a list of state names")
        self._hidden_states = states  # kept as a list, never glued into one string
        ...

    @property
    def init_probs(self) -> dict[str, float]:
        return self._initial

    @init_probs.setter
    def init_probs(self, init: dict[str, float]) -> None:
        if set(init) != set(self.hidden_states):  # one entry for every state
            raise ValueError("init_probs needs exactly one entry per state")
        if not np.isclose(sum(init.values()), 1):  # should be M0 = 1, all others 0
            raise ValueError("init_probs must sum to 1")
        self._initial = init
        ...

    @property
    def trans_probs(self) -> dict[str, dict[str, float]]:
        return self._transition

    @trans_probs.setter
    def trans_probs(self, trans: dict[str, dict[str, float]]) -> None:
        for state, row in trans.items():  # check one row at a time
            if any(p > 0 for t, p in row.items() if t not in self.allowed[state]):
                raise ValueError(f"{state} has a forbidden arrow above 0")  # decision 7
            if self.allowed[state] and not np.isclose(sum(row.values()), 1):
                raise ValueError(f"{state} row must sum to 1")  # End has no arrows, so its row of 0s is skipped
        self._transition = trans
        ...

    @property
    def emit_probs(self) -> dict[str, dict[str, float]]:
        return self._emission

    @emit_probs.setter
    def emit_probs(self, emit: dict[str, dict[str, float]]) -> None:
        for state, row in emit.items():  # check one row at a time
            if state.startswith("D") or state in ("M0", f"M{self.L + 1}"):
                raise ValueError(f"{state} is silent and must not have an emission row")
            if set(row) != set(self.alphabet):  # all 20 letters present
                raise ValueError(f"{state} needs a probability for every letter")
            if not np.isclose(sum(row.values()), 1):
                raise ValueError(f"{state} row must sum to 1")
        self._emission = emit
        ...

    def classify_columns(self) -> list[bool]:
        """Mark each MSA column as match (True) or insert (False). Decisions 1.

        Returns:
            list[bool]: one entry per column

        Examples:
            >>> phmm.classify_columns()      # motif1
            [True, True, False, False, True]
        """

        seqs = list(self.msa.values())  # just the aligned strings, names not needed
        n_seqs = len(seqs)  # 4 for motif1, 5 for motif2
        n_cols = len(seqs[0])  # 5 for motif1, 6 for motif2
        if any(len(s) != n_cols for s in seqs):  # every row of an alignment must be the same length
            raise ValueError("All aligned sequences must be the same length")
        is_match = []  # will hold True or False for each column
        for col in range(n_cols):  # look at one column at a time
            n_gaps = sum(s[col] == "-" for s in seqs)  # count the gaps in this column
            is_match.append(n_gaps < n_seqs / 2)  # match if fewer than half are gaps, decision 1
        return is_match  # [True, True, False, False, True] for motif1
        ...


    def build_states(self) -> list[str]:
        """List all 3L+3 state names in a fixed order. Decision 3.

        Returns:
            list[str]: e.g. ['M0', 'I0', 'M1', 'I1', 'D1', ..., 'M4']

        Examples:
            >>> len(phmm.build_states())     # motif1, L = 3
            12
        """

        states = ["M0", "I0"]  # Begin is M0, and I0 lets letters come before the first match
        for k in range(1, self.L + 1):  # one group of three states per match column
            states += [f"M{k}", f"I{k}", f"D{k}"]  # match, insert and delete for position k
        states.append(f"M{self.L + 1}")  # End is M{L+1}, which is M4 for motif1
        return states  # 3L + 3 names in a list, never glued into one string
        ...

    def allowed_transitions(self) -> dict[str, list[str]]:
        """For each state, the states it is allowed to move to. Decision 4.

        Returns:
            dict[str, list[str]]: from_state -> list of to_states

        Examples:
            >>> phmm.allowed_transitions()["D2"]
            ['D3', 'M3', 'I2']
        """

        allowed = {}  # will hold from_state -> list of to_states
        for k in range(0, self.L + 1):  # positions 0 to L, position 0 is Begin and I0
            nxt = f"M{k + 1}"  # the next match state, which is End when k == L
            to_D = [f"D{k + 1}"] if k < self.L else []  # there is no D{L+1}
            allowed[f"M{k}"] = [nxt, f"I{k}"] + to_D  # M0 is Begin, so Begin goes to M1, I0, D1
            allowed[f"I{k}"] = [f"I{k}", nxt] + to_D  # an insert state can loop on itself
            if k >= 1:  # there is no D0
                allowed[f"D{k}"] = to_D + [nxt, f"I{k}"]  # D2 goes to D3, M3, I2
        allowed[f"M{self.L + 1}"] = []  # End has no arrows out
        return allowed
        ...

    def label_paths(self) -> dict[str, list[tuple[str, str | None]]]:
        """Turn each aligned sequence into its state path (Phase 1 by hand).

        Returns:
            dict: seq name -> list of (state, letter); letter is None for D states

        Examples:
            >>> phmm.label_paths()["seq2"]
            [('M0', None), ('M1', 'V'), ('D2', None), ('M3', 'N'), ('M4', None)]
        """

        is_match = self.classify_columns()  # [True, True, False, False, True] for motif1
        paths = {}  # will hold seq name -> list of (state, letter)
        for name, seq in self.msa.items():  # label one sequence at a time
            path = [("M0", None)]  # every path starts at Begin
            k = 0  # the last match position passed, so inserts go to I{k}, decision 2
            for col, letter in enumerate(seq):  # walk along the columns
                if is_match[col]:  # match column
                    k += 1  # move to the next model position
                    if letter == "-":
                        path.append((f"D{k}", None))  # gap in a match column is a delete state
                    else:
                        path.append((f"M{k}", letter))  # letter in a match column
                elif letter != "-":  # insert column with a letter
                    path.append((f"I{k}", letter))  # seq4's A and D land in I2
                # a gap in an insert column is skipped, nothing is added
            path.append((f"M{self.L + 1}", None))  # every path ends at End
            paths[name] = path
        return paths
        ...

    def count_paths(self) -> tuple[dict, dict]:
        """Count emissions and transitions over all labelled paths (Phase 1 table).

        Returns:
            tuple: (emit_counts, trans_counts), both dict of dict of int

        Examples:
            >>> emit_counts, trans_counts = phmm.count_paths()
            >>> emit_counts["M1"]
            {'V': 3, 'I': 1}
            >>> trans_counts["M1"]
            {'M2': 3, 'D2': 1}
        """

        paths = self.label_paths()  # seq name -> list of (state, letter)
        emit_counts = {s: {} for s in self.hidden_states}  # will hold state -> {letter: count}
        trans_counts = {s: {} for s in self.hidden_states}  # will hold from_state -> {to_state: count}
        for path in paths.values():  # one sequence at a time
            for state, letter in path:  # every step on the path
                if letter is not None:  # D states, Begin and End have no letter
                    emit_counts[state][letter] = emit_counts[state].get(letter, 0) + 1
            for (from_state, _), (to_state, _) in zip(path, path[1:]):  # each neighbouring pair is one arrow
                trans_counts[from_state][to_state] = trans_counts[from_state].get(to_state, 0) + 1
        return emit_counts, trans_counts  # emit_counts["M1"] is {"V": 3, "I": 1}
        ...

    def estimate_emissions(self, emit_counts: dict) -> dict[str, dict[str, float]]:
        """Match states use (count + b)/(total + 20b); insert states uniform 1/20;
        D states have no row. Decisions 5, 6.

        Examples:
            >>> round(phmm.emit_probs["M1"]["V"], 3)    # 4/24
            0.167
        """
        emit = {}  # will hold state -> {letter: probability}
        n_letters = len(self.alphabet)  # 20
        for state in self.hidden_states:
            if state in ("M0", f"M{self.L + 1}"):  # Begin and End are silent
                continue
            if state.startswith("M"):  # real match states M1 to ML
                counts = emit_counts[state]  # {"V": 3, "I": 1} for M1
                total = sum(counts.values())  # 4 for M1
                b = self.pseudo_emit  # 1
                emit[state] = {a: (counts.get(a, 0) + b) / (total + n_letters * b)
                               for a in self.alphabet}  # the instructions' formula, V in M1 is 4/24
            elif state.startswith("I"):  # insert states
                emit[state] = {a: 1 / n_letters for a in self.alphabet}  # uniform 1/20, decision 6
            # D states are silent and get no row
        return emit
        ...

    def estimate_transitions(self, trans_counts: dict) -> dict[str, dict[str, float]]:
        """(count + alpha) over allowed arrows only; forbidden arrows = 0. Decision 7.

        Examples:
            >>> round(phmm.trans_probs["M1"]["M2"], 3)  # 4/7
            0.571
        """
        trans = {}  # will hold from_state -> {to_state: probability}
        alpha = self.pseudo_trans  # 1
        for state in self.hidden_states:
            trans[state] = {s: 0.0 for s in self.hidden_states}  # every arrow starts at 0, forbidden ones stay 0
            targets = self.allowed[state]  # the allowed arrows for this state
            if not targets:  # End has no arrows out, so its row stays all 0
                continue
            counts = trans_counts[state]  # {"M2": 3, "D2": 1} for M1
            total = sum(counts.get(t, 0) for t in targets) + alpha * len(targets)  # 4 + 3 = 7 for M1
            for t in targets:  # pseudocount only on allowed arrows
                trans[state][t] = (counts.get(t, 0) + alpha) / total  # M1 to M2 is 4/7
        return trans
        ...

    def profile_forward(self, sequence: str) -> tuple[float, dict]:  
        """Log P(sequence | model), summed over all paths, D states at the same
        position, End included (Durbin p.153). Decisions 8, 9.

        Returns:
            tuple: (log_prob, forward lattice)
        """
        seq = sequence.upper()  # test letters in the same case as the alphabet
        n = len(seq)  # 5 for every test sequence
        end = f"M{self.L + 1}"  # End state, M4 for motif1
        with np.errstate(divide="ignore"):  # log(0) becomes -inf without a warning, decision 9
            log_t = {a: {b: np.log(p) for b, p in row.items()} for a, row in self.trans_probs.items()}
            log_e = {s: {c: np.log(p) for c, p in row.items()} for s, row in self.emit_probs.items()}
        preds = {s: [] for s in self.hidden_states}  # will hold state -> states that can arrive there
        for from_state, targets in self.allowed.items():  # flip the allowed table around
            for to_state in targets:
                preds[to_state].append(from_state)  # preds["M3"] is ["M2", "I2", "D2"]
        F = {s: np.full(n + 1, -np.inf) for s in self.hidden_states}  # the lattice, everything starts at log(0)
        F["M0"][0] = 0.0  # log(1), every path is at Begin before any letter
        for i in range(0, n + 1):  # columns 0 to n
            for state in self.hidden_states:  # build_states() order, so D_k can use D_{k-1} in the same column
                if state in ("M0", end):  # Begin is already set and End is done after the loop
                    continue
                if state.startswith("D"):  # silent, uses the same column i
                    F[state][i] = np.logaddexp.reduce(
                        [F[p][i] + log_t[p][state] for p in preds[state]])  # sum over arrivals, in log space
                elif i >= 1:  # M or I emits letter number i, uses column i - 1
                    F[state][i] = log_e[state][seq[i - 1]] + np.logaddexp.reduce(
                        [F[p][i - 1] + log_t[p][state] for p in preds[state]])  # emission plus sum over arrivals
        F[end][n] = np.logaddexp.reduce(
            [F[p][n] + log_t[p][end] for p in preds[end]])  # termination, M3, I3 or D3 into End
        return F[end][n], F  # log P(sequence | model) and the full lattice
        ...

    def profile_viterbi(self, sequence: str) -> tuple[float, list[str]]:
        """Best single path and its log probability. Decisions 8, 9.

        Returns:
            tuple: (log_prob, list of state names from M0 to End)
        """

        seq = sequence.upper()  # test letters in the same case as the alphabet
        n = len(seq)  # 5 for every test sequence
        end = f"M{self.L + 1}"  # End state, M4 for motif1
        with np.errstate(divide="ignore"):  # log(0) becomes -inf without a warning, decision 9
            log_t = {a: {b: np.log(p) for b, p in row.items()} for a, row in self.trans_probs.items()}
            log_e = {s: {c: np.log(p) for c, p in row.items()} for s, row in self.emit_probs.items()}
        preds = {s: [] for s in self.hidden_states}  # will hold state -> states that can arrive there
        for from_state, targets in self.allowed.items():  # flip the allowed table around
            for to_state in targets:
                preds[to_state].append(from_state)  # preds["M3"] is ["M2", "I2", "D2"]
        V = {s: np.full(n + 1, -np.inf) for s in self.hidden_states}  # best log score for each cell
        TB = {s: [None] * (n + 1) for s in self.hidden_states}  # will hold (previous state, previous column)
        V["M0"][0] = 0.0  # every path starts at Begin
        for i in range(0, n + 1):  # columns 0 to n
            for state in self.hidden_states:  # build_states() order again
                if state in ("M0", end):
                    continue
                silent = state.startswith("D")  # D states emit nothing
                if not silent and i == 0:  # M and I need a letter, so column 0 stays empty
                    continue
                col = i if silent else i - 1  # D looks at the same column, M and I look one back
                scores = {p: V[p][col] + log_t[p][state] for p in preds[state]}  # every way to arrive
                best = max(scores, key=scores.get)  # the single best arrival, max in place of sum
                V[state][i] = scores[best] + (0.0 if silent else log_e[state][seq[i - 1]])  # add emission if M or I
                TB[state][i] = (best, col)  # remember where the best arrival came from
        end_scores = {p: V[p][n] + log_t[p][end] for p in preds[end]}  # M3, I3 or D3 into End
        best = max(end_scores, key=end_scores.get)  # best last state before End
        best_log = end_scores[best]  # log probability of the best path
        path = [end]  # build the path backwards from End
        state, col = best, n
        while state != "M0":  # follow the traceback until Begin
            path.append(state)
            state, col = TB[state][col]  # step to where this state came from
        path.append("M0")  # add Begin
        return best_log, path[::-1]  # flip so it reads Begin to End, as a list of names
        ...

    def forward_log_odds(self, sequence: str) -> float:
        """profile_forward log prob minus uniform null, len(sequence) * log(1/20). Decision 10."""

        log_p, _ = self.profile_forward(sequence)  # log P(sequence | model), the lattice is not needed here
        log_null = len(sequence) * np.log(1 / len(self.alphabet))  # uniform null, 1/20 per letter
        return log_p - log_null  # above 0 means the model explains it better than random letters
        ...

    def viterbi_log_odds(self, sequence: str) -> float:
        """profile_viterbi log prob minus uniform null, len(sequence) * log(1/20). Decision 10."""

        log_p, _ = self.profile_viterbi(sequence)  # log P(sequence | model), the lattice is not needed here
        log_null = len(sequence) * np.log(1 / len(self.alphabet))  # uniform null, 1/20 per letter
        return log_p - log_null  # above 0 means the model explains it better than random letters
        ...

    def classify(self, sequence: str, threshold: float = 0.0) -> bool:
        """True if log_odds(sequence) > threshold. Decision 11."""

        return self.forward_log_odds(sequence) > threshold  # True means positive, threshold fixed at 0 before testing
        ...

    def export_json(self, precision: int = 3) -> dict[str, str]:
        """init, trans and emit as JSON strings using to_json() from HMM.py."""

        return {"init": to_json(self.init_probs, precision),  # to_json() from HMM.py, unchanged
                "trans": to_json(self.trans_probs, precision),
                "emit": to_json(self.emit_probs, precision)}
        ...

# didn't include a profile_backward() because instructions only require Forward and Viterbi, and Backward is needed for Baum-Welch, which we deferred
```

project11.ipynb Pseudocode
```
import numpy as np  # np.isclose() and np.log() in the tests
import pandas as pd  # results tables
from profile_HMM import ProfileHMM, read_msa  # our class, which imports HMM.py

# load the data
msa1 = read_msa("phmm_train_motif1.fasta")  # training alignment for motif1
msa2 = read_msa("phmm_train_motif2.fasta")  # training alignment for motif2
test = read_msa("phmm_test_sequences.fasta")  # 3 positives and 3 negatives, all length 5

# test read_msa()
# test classify_columns() and L, decision 1
# test build_states(), decision 3
# test allowed_transitions(), decision 4
# test label_paths(), decision 2 and Phase 1
# test count_paths(), the Phase 1 count tables
# test estimate_emissions(), decisions 5 and 6
# test estimate_transitions(), decision 7
# test the replaced setters, decision 8
# test profile_viterbi() and profile_forward() on VGH, which uses only match states
# export the parameters
# score the test sequences against motif1, decisions 10 and 11
# sanity check against motif2
```

# Results
This section showcases what our tests do and their results. The actual tests are in the notebook.

Test read_msa():
```
# Checks the number of sequences in each file. The number of sequences is known beforehand, and the reading of fasta files is tested here.
# Check specific sequence names and values, including gaps. Checks that the data was read correctly, as it is written in the fasta file.
# Checks sequence lengths. Checks the length of each sequence to match the known number in the file.

Result: Test 1 passed: FASTA files parsed correctly.
```
Test 2: Column classification and profile length (Decision 1)
```
# Check column classification for both motifs
# Check profile lengths
# Test the 50% gap rule using a synthetic MSA
# Verify that exactly 50% gaps results in an insertion column

Result: Test 2 passed: Column classification and profile lengths are correct.
```
Test 3: State construction (Decision 3)
```
# Verify the expected number of states for both models
# Check the complete state list for motif1
# Verify that multi-character state names are stored as lists

Result: Test 3 passed: Hidden states are constructed correctly.
```
Test 4: Allowed transitions (Decision 4)
```
# Check transitions from Begin
# Check transitions from match, insertion and deletion states
# Check transitions at the final profile position
# Verify that End has no outgoing transitions
# Check a forbidden transition

Result: Test 4 passed: Allowed transitions are correct.
```
Test 5: Labelled state paths (Decision 2)
```
# Check a sequence containing only match states
# Check a sequence containing a deletion
# Check a sequence containing consecutive insertions

Result: Test 5 passed: Labelled state paths are correct.
```
Test 6: Emission and transition counts (Phase 1 count tables)
```
# Check match state emission counts
# Check insertion state emission counts
# Verify that deletion states have no emission counts
# Check transition counts

Result: Test 6 passed: Emission and transition counts are correct.
```
Test 7: Emission probability estimation (Decisions 5 and 6)
```
# Check match state emission probabilities with pseudocounts
# Check the probability of an unobserved amino acid
# Verify uniform insertion emission probabilities
# Verify that silent states have no emission distributions
# Verify emission probability normalization for both models

Result: Test 7 passed: Emission probabilities are correct.
```
Test 8: Transition probability estimation (Decision 7)
```
# Check hand-calculated transition probabilities from M1
# Check transition probabilities from a deletion state
# Verify normalization and forbidden transitions for both models

Result: Test 8 passed: Transition probabilities are correct.
```
Test 9: Replaced setters (Decision 8)
```
# Verify initial probabilities for both models
# Verify that the hidden_states setter rejects a string
# Verify that the init_probs setter rejects missing states
# Verify that the trans_probs setter rejects forbidden transitions
# Verify that the emit_probs setter rejects emissions from silent states

Result: Test 9 passed: Replaced setters work correctly.
```
Test 10: Profile Forward and Viterbi algorithms (Decisions 8 and 9)
```
# Calculate the Forward and Viterbi log probabilities
# Verify the expected match-only Viterbi path
# Manually calculate the probability of the match-only path
# Compare the expected log probability with Viterbi
# Verify that Forward includes at least the probability of the best path
# Verify that both log probabilities are finite

Result: Forward log probability: -8.213050812934341
        Viterbi log probability: -8.490569916295795
        Viterbi path: ['M0', 'M1', 'M2', 'M3', 'M4']
        Test 10 passed: Forward and Viterbi checks passed.
```
Test 11: Consecutive silent deletion states
```
# Build a simple model with four match positions
# Score a sequence missing two consecutive match positions
# Verify the expected path containing consecutive deletions
# Verify that deletion states do not consume residues
# Verify that both algorithms return finite log probabilities

Result: Viterbi path: M0 -> M1 -> D2 -> D3 -> M4 -> M5
        Test 11 passed: Consecutive silent deletion states are handled correctly.
```
Test 12: Export model parameters
```
params1 = phmm1.export_json()
params2 = phmm2.export_json()
# Verify that all three parameter dictionaries were exported
# Save parameters for both models

Result: motif1 parameters exported successfully.
        motif2 parameters exported successfully.
NOTE: The exact parameters are in the motif1_parameters.json and motif2_parameters.json files in this directory
```
Test 13: Score test sequences against motif1 (Decisions 10 and 11)
```
For each sequence:
    # Calculate Forward and Viterbi log-odds scores
    # Determine expected and predicted classifications
# Display results as a table
# Calculate classification accuracy

Result: Classification accuracy: 50.00%
NOTE: Result shows a table for each sequence classified. Our model predicts a negative result for all 6 sequences, while there should be 3 positive and 3 negative.
```
Test 14: Explore alternative classification thresholds
```
# Define alternative thresholds, in this case: [0.0, -0.5, -1.0, -1.5, -2.0, -2.5]
# Repeat the same test as the test before, and report the accuracy for each threshold

Result: for each alternative threshold, the accuracy was, in order: [0.50, 0.50, 0.83, 1.00, 1.00, 0.67]
```
Test 15: Sanity check: Score test sequences against motif2 (Decision 12)
```
For each sequence: 
    # Calculate Forward and Viterbi log-odds scores
# Display motif2 results
# Compare Forward log-odds scores between the two models

Result: Please view the result in the notebook, as it is shown in easily viewable tables. Summary: accuracy still 50%, but this time the classifications are not all negative
```
Test 16: Interpret a Viterbi path for motif1
```
# Count each type of state, excluding Begin and End
# Verify that emitting states account for every residue
# Verify that every profile position is matched or deleted

Result: Sequence: VGQDH
        Viterbi path: M0 -> M1 -> M2 -> I2 -> I2 -> M3 -> M4
        Viterbi log probability: -16.7201
        Viterbi log-odds: -1.7414
        Match states: 3
        Insertion states: 2
        Deletion states: 0
```
Test 17: Benchmarking against HMMER
```
# Read globins4.afa as train data
# Read benchmark_test.fasta as test data. Note this file was formed by combining all 181 sequences in the HMMER tutorial directory, meaning all globins, pkinases, and fn3 sequences.
# Read hmmer_reference_scores.tsv as "True" results to compare against
# Train the model on the training data
# Score every sequence in the test data
# Find all calls in HMMER results file with e-value < 0.01 and all positive results in our data. Compare the two for agreement.

Result: Same call on 181 of 181 sequences
```
# Successes
We can successfully say that the log-odds generated by our code is correct. Checked against hand calculated results and tested using the notebook to show that the code itself is functional and accurate despite the classification results that we got. Using both the forward log odds and viterbi log odds also gives us a good check where the viterbi log odds must be lower than the forward log odds, which is also tested. Our code also handles delete states correctly, as they are states that do not emit anything. The motif_parameters.json files also showcase the output parameters using the test fasta files. Both of which look reasonable and correct. All of these successes support our decision making as described above.

# Struggles
Decision making was difficult from the start. Please read the decisions section above for detailed information. The decisions were made early in the project so that everything downstream was built based on them. And any inaccuracies or mistakes are likely to come from faulty decision making as well. Besides that, our true results from the test files did not match our predicted results. This resulted in a 50% accuracy for the model. We believe that the test sequences used could be the issue rather than the code itself as the short length of the sequences makes the penalty from each gap too severe. Therefore, a direct improvement to our project would be find a better set of sequences to test the code on.

# Personal Reflection
### Ildiko Polyak


### Selin Uenal


### Ahmed Salman
Thanks to my team, coding this project was possible in the first place. All of the decision making that went in, pseudocode writing, coding, and testing was all possible because both of them agreed to do their best with me even though they are both busy this week. Other than what has already been discussed above on all of these steps, I spent much time looking for a real test to put our code through and see how it performs compared to other profile HMMs available. Lucky for me, I found a tutorial dataset used for HMMER which is cited below. Unlike our pHMM, HMMER uses a different data type for its sequences and so I asked Claude AI for help converting this data into fasta. Other than that, I also asked Claude AI to run HMMER on the original data and give a results file. Then, I ran the fasta files through our code and looked for % same calls (positive or negative) between HMMER and Claude. The TSV file claude gave me had e-values and I used 0.1 as the cutoff. I was surprised to see that our code and HMMER had 100% agreement on all calls but that could be caused by the test data itself. The tutorial data seems vetted to give clean results (since its a tutorial) and that might mean that it did not test our code as rigorously as possible. Still, just seeing that our results and a real tool like HMMER agree is a great confidence boost. That said, our code does not handle any data that contains non-standard AA so that is something we will need to improve in the future. Side note, the 181 sequences took about 90 seconds for scoring and 40 seconds for classification on my computer which seems slow to me. I do not know how fast HMMER would run.

# Citations
Eddy, S. (2018). HMMER/tutorial at master · eddyrivaslab/HMMER. GitHub. https://github.com/EddyRivasLab/hmmer/tree/master/tutorial 
This is the github repository for HMMER where i downloaded the original files for the "real data" test.

# Generative AI Appendix
Claude AI was used to help convert data from the HMMER tutorial to usable fasta format to run in our code. Also, it ran HMMER on the original data and gave me the results to compare to. This does mean that depending on Claude's implementation of HMMER, it could be a point of failure, but I do not have experience using HMMER so I cannot check. It was also used to convert my dictionaries into pandas dataframes to speed up the test, as it was slowed down earlier by heavy dictionary use.
