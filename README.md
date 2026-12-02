# Introduction

This project extends our Project 08 hidden Markov model code with the Forward, Backward, and Forward-Backward algorithms. Where Viterbi finds the single most probable path, these algorithms consider every possible path. Forward fills a table from left to right and sums its last column to get the probability of the whole sequence, P(x). Backward fills a table from right to left and recovers the same P(x). Forward-Backward combines the two tables to give the posterior probability of each state at each position, following Rabiner (1989) and Chapter 3 of Durbin et al. (1998).

The Project 08 HMM class now lives in classHMM.py, which is imported into project09.ipynb, so both files must be downloaded together. The new algorithms are written as functions that take the model as input, which keeps the model separate from the algorithms that use it.

To prevent underflow, all calculations are done in log space, and sums use NumPy's `np.logaddexp.reduce()`. Forward and Backward results are compared with a relative tolerance of 10⁻⁹ on the log scale, because rounding error grows with sequence length and a fixed tolerance would eventually reject correct results.

All required functionality was completed. The notebook tests the functions on hand-calculated examples, the example from the project instructions, the example from the Module 09 lecture, a three-state model, zero probabilities, invalid inputs, and a 6,000-symbol sequence. It also includes an example where posterior decoding gives a different path than Viterbi.

# Pseudocode

```
# classHMM.py: the Project 08 HMM class, unchanged (model, validate(), check_observations(), log tables, viterbi_algorithm())
# project09.ipynb imports it and adds three functions that take the model as input

from classHMM import HMM
TOLERANCE = 1e-9    # relative tolerance on log P(x); absolute check on posterior column sums

forward(hmm, observations):
  hmm.check_observations(observations)
  forward_matrix = grid of -inf, rows = hmm.states, columns = positions

  # first column, same as Viterbi
  for state in hmm.states:
    forward_matrix[state, 0] = log_init[state] + log_emit[state][observations[0]]

  # left to right: ADD every way in (Viterbi took the max)
  for column in 1 .. last:
    for current_state in hmm.states:
      incoming = [forward_matrix[previous, column-1] + log_trans[previous][current_state] for every previous state]
      forward_matrix[current_state, column] = np.logaddexp.reduce(incoming) + log_emit[current_state][observations[column]]

  log_prob = np.logaddexp.reduce(last column of forward_matrix)
  return forward_matrix, log_prob

backward(hmm, observations):
  hmm.check_observations(observations)
  backward_matrix = grid of -inf; last column = 0    # log(1): nothing left to explain

  # right to left: emission comes from the NEXT position
  for column in second-to-last .. 0:
    for current_state in hmm.states:
      outgoing = [log_trans[current_state][next] + log_emit[next][observations[column+1]] + backward_matrix[next, column+1] for every next state]
      backward_matrix[current_state, column] = np.logaddexp.reduce(outgoing)

  # finish: start x first emission x backward value (the instructions' formula leaves out the first two)
  log_prob = np.logaddexp.reduce([log_init[s] + log_emit[s][observations[0]] + backward_matrix[s, 0] for every state s])
  return backward_matrix, log_prob

forward_backward(hmm, observations):
  forward_matrix, forward_log_prob = forward(hmm, observations)
  backward_matrix, backward_log_prob = backward(hmm, observations)
  if not np.isclose(forward_log_prob, backward_log_prob, rtol=TOLERANCE, atol=0): raise ValueError

  posterior = np.exp(forward_matrix + backward_matrix - forward_log_prob)    # multiply, divide by P(x)
  if not np.allclose(posterior.sum(axis=0), 1, rtol=TOLERANCE, atol=0): raise ValueError

  return {"posterior", "forward", "backward", "log_prob"}    # everything Baum-Welch will need
```

# Results
This section will contain our test results, the tests can be found in the notebook itself:

Test 1 (single observation): 
  ```
  log P(x): -1.5141  expected: -1.5141
  Posterior: [0.8182 0.1818]  expected: [0.8182 0.1818]
  Test 1 passed!
  ```

Test 2 (Two observations):
```
  P(x): 0.0832  expected: 0.0832
  Posterior:
   [[0.3462 0.3462]
   [0.6538 0.6538]]
  Expected:
   [[0.3462 0.3462]
   [0.6538 0.6538]]
  Test 2 passed!
```

Test 3 (Provided observation sequence):
```
  Forward log-probability: -8.623461496768254  expected: about -8.6235
  Backward log-probability: -8.623461496768252  expected: same as forward
  Posterior probabilities:
   [[0.8639 0.8359 0.5806 0.5806 0.8359 0.8639]
   [0.1361 0.1641 0.4194 0.4194 0.1641 0.1361]]
  Expected E row: [0.8639 0.8359 0.5806 0.5806 0.8359 0.8639]
  Test 3 passed!
```

Test 4 (Three-state model):
```
  Forward log P(x): -2.9188221596405572  Backward log P(x): -2.9188221596405572
  Posterior:
   [[0.5943 0.2644 0.3231 0.1523]
   [0.3106 0.4361 0.463  0.4062]
   [0.0951 0.2996 0.2139 0.4415]]
  Column sums: [1. 1. 1. 1.]
  Test 4 passed!
```

Test 5 (Viterbi vs. posterior decoding):
```
  Viterbi path: ['E', 'E', 'E']
  Posterior path: ['E', 'I', 'I']
  Posterior (rows E, I):
   [[0.7292 0.4625 0.4032]
   [0.2708 0.5375 0.5968]]
  Test 5 passed!
```

Test 6 (Zero probabilities):
```
  log P(x): -0.6931471805599453  expected: -0.6931471805599453
  Posterior:
   [[1. 0.]
   [0. 1.]]
  Test 6 passed!
```

Test 7 (Invalid observations):
```
  forward(''): observation sequence is empty
  forward('ACN'): symbols not in the alphabet: {'N'}
  backward(''): observation sequence is empty
  backward('ACN'): symbols not in the alphabet: {'N'}
  forward_backward(''): observation sequence is empty
  forward_backward('ACN'): symbols not in the alphabet: {'N'}
  Test 7 passed!
```

Test 8 (Long observation sequence):
```
  Sequence length: 6000
  Forward log-probability: -8487.823689332818
  Backward log-probability: -8487.823689333723
  Test 8 passed!
```

Test 9 (Example from the Module 09 lecture):
```
  P(x): 0.01103  lecture: 0.01103
  Posterior D row: [0.28 0.67 0.66 0.9  0.91]  lecture: [0.28 0.67 0.66 0.90 0.91]
  Test 9 passed!
```

# Successes
Our code successfully passes all tests added. Including tests checking for two states or more, long observation sequences, zero probabilities, and even the example from the lecture. I would like to note the "long observation sequence" test which produces different exact values for the forward and backward algorithms at high precision, but the code uses `isclose()` and `allclose()` to check that the results are similar which passes the test. We also correctly produced the same result for both the forward and backward algorithms, which helps show that the code works. We also decided to keep the algorithms separate from the model (except viterbi) which, as far as we understand, could help in the future when developing the Baum-Welch algorithm. Reminder that this code file requires the `classsHMM.py` file in the same directory to work.

# Struggles
Understanding and selecting the tolerance we use for the code was challenging. As we stated in the introduction, we used a tolerance of 10⁻⁹ to check the results of the forward algorithm against the backward algorithm. This is important because as the model and the observation contain more states and positions (and therefore the trellis is larger), the probabilities stored in each cell of the trellis grow smaller and smaller. Errors such as underflow and rounding errors could potentially "lose" information that should be stored in the trellis which changes the results of the forward and backward algorithms, and therefore we decided to use `isclose()` and `allclose()` to help minimize the issue.

# Personal Reflection
### Ildiko Polyak

Reading the primer, the lecture, and Chapter 3 of Durbin et al. before our meeting helped me come in with a clear plan. Seeing that the Forward algorithm is the same as Viterbi except that it adds every way into a box instead of keeping the best one Marcus about posterior decoding helped us decide where the project should end.  The hardest part for me was the tolerance. At first a smaller tolerance seemed better, but seeing that rounding error grows with sequence length showed me why a relative tolerance on the log scale is the right choice. I also learned that a notebook can't simply be imported like a Python file, and Ahmed's choice to write the algorithms as functions separate from the model was a new way of thinking about design for me. I'm curious to see how that choice works for Baum-Welch in the next project.

The overall concepts for this project were not that difficult, but I am still intimidated to start and surprised to find that I am catching on much quicker than I have been during the semester.  I really enjoy working with my group, we have a nice flow of wroking together to conceptualize the project from the start and then learning from each others strengths along the way as the project comes together.

### Selin Uenal
While doing peer reviews for project 8, I noticed that some groups used `assert` statements in their tests, so I decided to look into this and incorporate them into our testing for this project. I found this to be a useful way to verify that our algorithms were producing the expected results rather than just printing the outputs and checking them manually. I also found it interesting to compare the Viterbi path to the posterior-decoded path and see how the two approaches could produce different results using the same HMM. Coming up with different test cases and manually calculating some of the expected probabilities helped me better understand the algorithms themselves. I feel like I have a better understanding of how to design meaningful tests and hope to continue building on this in future projects.

### Ahmed Salman
Deciding over how to design the project to make it easy for the user to read, import, and use was an important step in this project. We had the option to write everything in one class as we did for the previous project, or separate the core of the HMM and the functions that use it. We decided that keeping the HMM model itself and the functions that need the model separate would make it easier to read and build upon the model. The HMM model is made up of the initial, transition, and emission probabilities plus the matrices and the validation for them. You might see that the Viterbi Algorithm is still in the class, even though we separated the rest of the algorithm, and separating it from the class would be the next goal. I would love to hear what other people think the class should contain compared to what should be left as functions outside. Do you keep everything in? Why? This is still a point of conversation for us and I would like to know what you think.

# Citations

Durbin, R., Eddy, S. R., Krogh, A., & Mitchison, G. (1998). Biological sequence analysis: Probabilistic models of proteins and nucleic acids. Cambridge University Press. https://doi.org/10.1017/CBO9780511790492

Harris, C. R., Millman, K. J., van der Walt, S. J., Gommers, R., Virtanen, P., Cournapeau, D., Wieser, E., Taylor, J., Berg, S., Smith, N. J., Kern, R., Picus, M., Hoyer, S., van Kerkwijk, M. H., Brett, M., Haldane, A., del Río, J. F., Wiebe, M., Peterson, P., … Oliphant, T. E. (2020). Array programming with NumPy. Nature, 585(7825), 357–362. https://doi.org/10.1038/s41586-020-2649-2

Rabiner, L. R. (1989). A tutorial on hidden Markov models and selected applications in speech recognition. Proceedings of the IEEE, 77(2), 257–286. https://doi.org/10.1109/5.18626

# Generative AI Appendix

Anthropic Claude AI (Opus 5.5) was used to explain the tolerance concepts for the project as well as NumPy's `np.logaddexp.reduce()` usage.

Anthropic Claude AI (Opus 5.5) was used to help brainstorm validation tests for these algorithms. I used it to better understand how to use `assert`, `isclose()`, and `allclose()` to validate results. I adapted the suggested tests to align with our implementation and project requirements.
