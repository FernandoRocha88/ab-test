# Marketing Analyst Case Exercise — Questions

> **Source:** `input/Marketing Analyst Case Exercise.xlsx`, tab **Questions**.
> Workbook tabs: *Questions*, *State Profitability*, *Dataset*.

## Background

### Context

Farmers Insurance is working to grow online auto insurance sales by improving the digital shopping experience. Customers come to the site from sources like price comparison websites (Aggregators) and online ads (Paid Search).

### Business Problem

Conversion rates for Aggregators are below target in some states. Recently, we ran an A/B test with a different experience to improve conversion for these higher risk customers. The dataset provided shows a typical online sales funnel and can be used to evaluate where customers drop off and how performance differs across customer segments.

### AI Usage

No restriction or limit.

## Test Setup

- **Test Name:** Routing Optimization (Control vs. Variant)
- **Goal:** Increase bind rate and policies by routing customers in some states to BW earlier in the insurance shopping journey.
- **Test Population:** Aggregator and Search traffic in 10 states

## Data Definitions

- **Channel:** The marketing source through which a user arrives that generates clicks (e.g., Aggregators, Paid Search). Aggregators come from price comparison websites where customers can get multiple quotes from multiple carriers. Paid Search can come from Paid Search Ads based on key search words.
- **Quote Start:** # of users who begin the quoting process after landing on the website.
- **Quote Complete:** # of users who successfully complete the quote process and receive a price. This reflects users who make it through all required quote interview questions (vehicles, drivers, etc.)
- **Bind Start:** # of users who initiate the purchase flow after receiving a quote (e.g. click “Buy Now” or begin checkout/payment steps)
- **Bind:** # of users who successfully complete the purchase and bind a policy. This represents confirmed policy conversions
- **Written Premium:** The total dollar value of premiums generated from bound policies. Calculated as the sum of premium amounts for all completed binds
- **Marketing Cost:** The total dollars spent to acquire traffic and generate leads through marketing channels

## Digital Metrics

| Digital Metric      | Formula                     |
| ------------------- | --------------------------- |
| Quote Complete Rate | Quote Complete/Quote Start  |
| Bind Start Rate     | Bind Start/Quote Complete   |
| Bind Complete Rate  | Bind/Bind Start             |
| Throughput          | Bind/Quote Start            |

## Directions & Questions

**Directions:** Using the data/information in the Dataset tab, create a presentation that anwers the following questions.

### Q1

How did the test perform, control vs test? Breakout the results by key Digital metrics across the funnel. Where is the lift/drop-off happening in the funnel?

### Q2

How did the test perform in terms of throughput broken out by marketing channel, state profitability tier, and device? Are there specific segments where the test performs significantly better or worse?

### Q3

If we rolled this out nationally, what would be the expected incremental bind impact based on current results? Assume we get 500K quote starts countrywide per month and have an average throughput of 3%.

### Q4

Based on the data from above and marketing efficiency (Cost per Policy) and revenue efficiency (Premium per Policy), should we scale this test nationally or pull it?

### Q5

Based on your analysis, where would you recommend the Variant should be deployed?

### Q6

What other recommendations would you make?

## Open Points

- **Typo in source:** "anwers" in the Directions (should be "answers"). Kept verbatim above.
- **"BW" is not defined in the source.** Likely **Bristol West**, Farmers' non-standard auto brand for higher-risk drivers. This matches the Business Problem ("higher risk customers") and the Test Setup goal (routing customers to BW earlier in the journey). *Inference, to be confirmed.*
