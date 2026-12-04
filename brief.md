# Show test statistic curves

- I want to see what LRS, FTS(narrow), and FTS(wide) look like for the asimov data set for the FAIR universe data set.
- This should be a 3x3 figure for each test stat at mu*=0.5, 1, and 2 for alpha=0.9, 1, 1.1, and the style should match higgs_example_constructions_labeled(1).png as closely as possible.
- Make this figure right away, then start experiments.

# Retry GMM coverage

- Find how the coverage figures were set up for the GMM example and retry at mu* in (0.5, 1.5), nu*=0.5. This is to see if we can fix the undercoverage seen in gaussian_mixture_coverage_lines_..._1sigma in this region.

# Try 5 sigma comparison

- Let's set up an experiment which will test the asymptotic cutoffs for FAIR universe data set up to 5sigma.
- This should start out by displaying the 1,2,3,4,5 sigma cutoffs at a range of fixed nu as a function of mu for each of the three test statistics (so 3 columns (by test stat) and 3 rows (by fixed nu)). Start with a draft of this right away, then proceed to experiments.
- Then start with 1M toys for MC simulation at mu*=1, each nu*, and each test statistic, and each sigma level. Let's plot these points on top of the curves.