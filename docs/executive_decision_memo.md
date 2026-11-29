# Executive Decision Memo: Marketplace Pricing & Monetization

## Contexto de Negocio

The marketplace must grow transaction value without mistaking gross merchandise
value (GMV) for contribution. Take-rate changes can alter seller pricing; shipping
incentives can raise conversion while transferring fulfillment cost to the
platform; payment-fee absorption can improve checkout economics for buyers while
reducing contribution. Olist is observational transaction data, not a randomized
pricing experiment, so its elasticity estimates are directional and potentially
confounded.

## Hypotheses

1. A measured reduction in buyer-visible shipping cost increases completed
   orders, with a larger response in categories with higher estimated price
   sensitivity.
2. The incremental contribution from promoted orders exceeds both shipping
   subsidy and payment-processing costs.
3. A modest take-rate change, after seller pass-through, increases net
   contribution without breaching a pre-agreed conversion guardrail.

## Diseño Experimental y Métricas Guardrail

Randomize eligible customers (or stable customer clusters) 1:1, stratified by
category, region, and prior spend. Keep assignment sticky across devices where
possible, run through at least one full weekly cycle, and pre-register the
primary metric, minimum detectable effect (MDE), exclusions, and stopping rule.
Use the provided power calculator with historical outcome variance; inflate
sample size for clustering, attrition, and multiple comparisons.

**Primary metric:** net contribution per eligible customer, including commission
revenue less shipping subsidy and absorbed processing fees. **Secondary
metrics:** conversion, orders per customer, GMV, AOV, and seller retention.
**Guardrails:** cancellations/returns, delivery performance, seller margin or
churn, fraud, payment failures, and contribution per order. Report intention to
treat first; use IPW/CATE only as sensitivity and heterogeneity analyses, not as
a substitute for random assignment.

## Hallazgos Cuantitativos (GMV vs. Margen Neto)

The repository produces estimates from the local data, but no real Kaggle files
were supplied for this memo. The following is an explicitly illustrative
scenario, not an observed Olist result:

| Scenario | GMV | Commission (12%) | Shipping subsidy | Processing fees (2.5%) | Net contribution |
|---|---:|---:|---:|---:|---:|
| Baseline: 100 orders × R$100 | R$10,000 | R$1,200 | R$200 | R$250 | R$750 |
| Promotion: GMV +8%, 100% fee absorption; subsidy rises by R$200 | R$10,800 | R$1,296 | R$400 | R$270 | R$626 |

In this example, GMV rises 8% while net contribution falls R$124 (16.5%). The
decision therefore cannot be made from GMV lift or conversion alone. Replace
these scenario assumptions with randomized estimates and fully loaded costs
before launch.

## Recomendación Accionable y Riesgos

Run a capped, randomized shipping-incentive test before broad rollout. Scale only
if the lower confidence bound for incremental net contribution clears zero and
all guardrails pass. Test take-rate changes separately to avoid treatment
interference, and publish category-level results only when sample sizes support
them. Monitor seller pass-through, cross-category substitution, repeat purchase,
and contribution after refunds. Olist's historical selection, product mix,
one-time purchase patterns, and incomplete cost data limit causal interpretation;
synthetic fallback results are for pipeline validation only, never commercial
decision-making.
