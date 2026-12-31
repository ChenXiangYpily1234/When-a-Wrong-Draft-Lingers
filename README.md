<h1 align="center">When a Wrong Draft Lingers</h1>
<p align="center"><strong>Markov-Consistent Policy Optimization for LLM Reasoning</strong></p>
<p align="center">
  <a href="MPO/"><strong>Training &amp; Inference</strong></a> ·
  <a href="OOD-History-Triplet/"><strong>Benchmark</strong></a> ·
  <a href="#main-results"><strong>Results</strong></a> ·
  <a href="#quick-start"><strong>Quick Start</strong></a>
</p>

**Can a model ignore a wrong draft once it has the right information?** A model can recover the correct roots, 1 and 2, yet still answer 6 because an earlier draft summed the transformed values, 2 and 4. We test this failure by holding the problem and working state fixed and changing only the draft.

> On 825 matched problems, MPO improves Wrong accuracy over GRPO by **4.48 percentage points** on Phi-4-mini, **17.34** on Qwen3-4B and **15.71** on Qwen2.5-7B using the archived results.

## Why drafts matter

<p align="center"><img src="figures/motivation.png" width="540" alt="A model repeats a discarded sum of 6 despite a corrected state giving roots 1 and 2."></p>

<p align="center"><em>Figure 1. A discarded calculation can still influence the final answer.</em></p>

## How MPO works

MPO pairs a successful attempt with a failed draft for the same problem. It trains the model to make consistent predictions from the same working state across different histories. On Qwen, the model revisits the problem and working state without seeing the failed draft again.

![MPO training on Qwen](figures/method.png)

<p align="center"><em>Figure 2. Pairing attempts, matching predictions and revisiting working states on Qwen.</em></p>

## Main results

**Table 1. Recovery on OOD-History-Triplet and single-turn performance** · [Download CSV](MPO/replay/table1.csv)

Each problem appears with no draft (**Clean**), a failed draft from another problem (**Unrelated**) and a failed draft for the same problem (**Wrong**). Within each model, **bold** marks the best score and <ins>underline</ins> marks the runner-up.

<table>
<thead>
<tr><th rowspan="2">Model</th><th rowspan="2">Policy</th><th colspan="5">OOD-History-Triplet</th><th colspan="5">Single-turn math</th><th>OOD science</th></tr>
<tr><th>Clean ↑</th><th>Unrelated ↑</th><th>Wrong ↑</th><th>G<sub>sem</sub> ↓</th><th>Wrong<br>Pass@16 ↑</th><th>MATH-500 ↑</th><th>Minerva<br>Math ↑</th><th>Olympiad<br>Bench ↑</th><th>AIME<br>2024–25 ↑</th><th>Math<br>Avg ↑</th><th>GPQA-<br>Diamond ↑</th></tr>
</thead>
<tbody>
<tr><th rowspan="7">Phi-4-mini-Instruct</th><td>Base</td><td align="right">37.83</td><td align="right">37.37</td><td align="right">27.42</td><td align="right"><ins>9.95</ins></td><td align="right"><ins>59.03</ins></td><td align="right">52.95</td><td align="right">20.08</td><td align="right">25.07</td><td align="right">5.62</td><td align="right">25.93</td><td align="right">23.67</td></tr>
<tr><td>GRPO</td><td align="right"><strong>41.24</strong></td><td align="right">38.67</td><td align="right">27.06</td><td align="right">11.61</td><td align="right">57.09</td><td align="right">59.99</td><td align="right">21.85</td><td align="right">26.62</td><td align="right"><ins>6.35</ins></td><td align="right">28.70</td><td align="right"><strong>26.26</strong></td></tr>
<tr><td>DAPO</td><td align="right">40.70</td><td align="right"><ins>39.18</ins></td><td align="right">27.54</td><td align="right">11.64</td><td align="right">58.06</td><td align="right"><ins>61.04</ins></td><td align="right"><ins>22.22</ins></td><td align="right"><ins>27.33</ins></td><td align="right">5.42</td><td align="right"><ins>29.00</ins></td><td align="right"><ins>25.63</ins></td></tr>
<tr><td>MRT</td><td align="right">37.85</td><td align="right">37.97</td><td align="right">27.12</td><td align="right">10.85</td><td align="right">58.42</td><td align="right">54.15</td><td align="right">19.49</td><td align="right">24.99</td><td align="right">5.10</td><td align="right">25.93</td><td align="right">21.97</td></tr>
<tr><td>VinePPO</td><td align="right">40.43</td><td align="right"><strong>39.25</strong></td><td align="right"><ins>28.00</ins></td><td align="right">11.25</td><td align="right">58.18</td><td align="right">58.25</td><td align="right">20.54</td><td align="right">26.87</td><td align="right"><strong>6.67</strong></td><td align="right">28.08</td><td align="right">23.71</td></tr>
<tr><td>SCoRe</td><td align="right"><ins>40.73</ins></td><td align="right">37.90</td><td align="right">27.50</td><td align="right">10.40</td><td align="right">58.79</td><td align="right">58.31</td><td align="right">21.74</td><td align="right">26.49</td><td align="right">5.73</td><td align="right">28.07</td><td align="right">23.90</td></tr>
<tr><th>MPO (Ours)</th><td align="right">39.93</td><td align="right">39.08</td><td align="right"><strong>31.54</strong></td><td align="right"><strong>7.54</strong></td><td align="right"><strong>62.18</strong></td><td align="right"><strong>61.06</strong></td><td align="right"><strong>22.43</strong></td><td align="right"><strong>27.83</strong></td><td align="right">5.94</td><td align="right"><strong>29.31</strong></td><td align="right">23.99</td></tr>
<tr><th rowspan="7">Qwen3-4B-Base</th><td>Base</td><td align="right">49.83</td><td align="right">31.09</td><td align="right">23.00</td><td align="right">8.09</td><td align="right"><ins>54.42</ins></td><td align="right">67.39</td><td align="right">24.61</td><td align="right">30.84</td><td align="right">8.23</td><td align="right">32.77</td><td align="right">16.35</td></tr>
<tr><td>GRPO</td><td align="right"><ins>55.11</ins></td><td align="right">28.39</td><td align="right">21.52</td><td align="right">6.86</td><td align="right">50.18</td><td align="right"><ins>75.51</ins></td><td align="right">31.11</td><td align="right"><strong>39.00</strong></td><td align="right"><strong>11.35</strong></td><td align="right"><ins>39.25</ins></td><td align="right">19.26</td></tr>
<tr><td>DAPO</td><td align="right">54.92</td><td align="right">23.20</td><td align="right">17.83</td><td align="right">5.36</td><td align="right">44.48</td><td align="right">75.38</td><td align="right"><ins>31.50</ins></td><td align="right"><ins>38.97</ins></td><td align="right">11.04</td><td align="right">39.22</td><td align="right"><ins>21.46</ins></td></tr>
<tr><td>MRT</td><td align="right">53.42</td><td align="right">30.76</td><td align="right">23.22</td><td align="right">7.54</td><td align="right">52.61</td><td align="right">74.31</td><td align="right">29.14</td><td align="right">36.52</td><td align="right">9.38</td><td align="right">37.34</td><td align="right">18.88</td></tr>
<tr><td>VinePPO</td><td align="right">54.04</td><td align="right">26.82</td><td align="right">21.89</td><td align="right"><ins>4.92</ins></td><td align="right">51.15</td><td align="right">74.56</td><td align="right">29.71</td><td align="right">37.38</td><td align="right">10.42</td><td align="right">38.02</td><td align="right">17.99</td></tr>
<tr><td>SCoRe</td><td align="right">52.48</td><td align="right"><ins>34.38</ins></td><td align="right"><ins>24.14</ins></td><td align="right">10.23</td><td align="right">52.61</td><td align="right">72.92</td><td align="right">28.47</td><td align="right">35.91</td><td align="right">9.06</td><td align="right">36.59</td><td align="right">21.15</td></tr>
<tr><th>MPO (Ours)</th><td align="right"><strong>56.25</strong></td><td align="right"><strong>36.70</strong></td><td align="right"><strong>38.86</strong></td><td align="right"><strong>-2.16</strong></td><td align="right"><strong>65.82</strong></td><td align="right"><strong>75.91</strong></td><td align="right"><strong>32.77</strong></td><td align="right">38.37</td><td align="right"><ins>11.25</ins></td><td align="right"><strong>39.57</strong></td><td align="right"><strong>24.12</strong></td></tr>
<tr><th rowspan="7">Qwen2.5-7B-Instruct</th><td>Base</td><td align="right">53.97</td><td align="right">51.83</td><td align="right">35.97</td><td align="right">15.86</td><td align="right">59.27</td><td align="right"><ins>74.86</ins></td><td align="right">30.15</td><td align="right">37.51</td><td align="right">10.00</td><td align="right">38.13</td><td align="right">32.17</td></tr>
<tr><td>GRPO</td><td align="right"><ins>54.14</ins></td><td align="right"><ins>51.98</ins></td><td align="right">34.80</td><td align="right">17.18</td><td align="right">57.94</td><td align="right">74.41</td><td align="right">31.25</td><td align="right"><ins>37.91</ins></td><td align="right">9.69</td><td align="right"><ins>38.32</ins></td><td align="right">32.48</td></tr>
<tr><td>DAPO</td><td align="right">53.37</td><td align="right">51.10</td><td align="right">34.45</td><td align="right">16.64</td><td align="right">57.58</td><td align="right">74.24</td><td align="right">31.02</td><td align="right">37.36</td><td align="right">9.38</td><td align="right">38.00</td><td align="right"><ins>33.59</ins></td></tr>
<tr><td>MRT</td><td align="right">53.16</td><td align="right">51.19</td><td align="right">34.76</td><td align="right">16.43</td><td align="right">59.15</td><td align="right">73.70</td><td align="right">30.08</td><td align="right">37.15</td><td align="right"><strong>10.52</strong></td><td align="right">37.86</td><td align="right">33.05</td></tr>
<tr><td>VinePPO</td><td align="right">53.29</td><td align="right">51.48</td><td align="right"><ins>38.30</ins></td><td align="right"><ins>13.18</ins></td><td align="right">60.36</td><td align="right">73.85</td><td align="right"><ins>31.27</ins></td><td align="right">36.06</td><td align="right"><ins>10.31</ins></td><td align="right">37.87</td><td align="right">31.66</td></tr>
<tr><td>SCoRe</td><td align="right">53.86</td><td align="right">51.96</td><td align="right">35.60</td><td align="right">16.36</td><td align="right"><ins>60.73</ins></td><td align="right">74.62</td><td align="right"><strong>31.46</strong></td><td align="right">37.30</td><td align="right">9.06</td><td align="right">38.11</td><td align="right"><strong>35.13</strong></td></tr>
<tr><th>MPO (Ours)</th><td align="right"><strong>54.33</strong></td><td align="right"><strong>52.86</strong></td><td align="right"><strong>50.51</strong></td><td align="right"><strong>2.36</strong></td><td align="right"><strong>73.45</strong></td><td align="right"><strong>75.53</strong></td><td align="right">30.54</td><td align="right"><strong>38.22</strong></td><td align="right">9.06</td><td align="right"><strong>38.34</strong></td><td align="right">32.80</td></tr>
</tbody>
</table>

Scores are Avg@16 (%) unless marked Pass@16. G<sub>sem</sub> is Unrelated minus Wrong in percentage points, calculated before rounding. Math Avg gives equal weight to the four math benchmarks. Qwen2.5-7B uses K₃-clipped GRPO (−15 to 15).

> [!NOTE]
> Qwen3-4B MPO scored **38.86%** on Wrong in the archive and **38.66%** on re-evaluation. Table 1 uses the archived score. [Read the provenance notes](MPO/docs/AUDIT.md).

## Quick start

With the [environment set up](MPO/README.md#environment), run these commands from the repository root to reproduce all 21 rows from archived counts without loading a model.

```bash
cd MPO
python replay_table.py
```

- **Train or evaluate** with the [training and inference guide](MPO/README.md) and [method configurations](MPO/docs/METHODS.md).
- **Run the benchmark** using the [evaluation guide](OOD-History-Triplet/README.md) and [data card](OOD-History-Triplet/DATA_CARD.md).
