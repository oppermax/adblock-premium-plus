
# adblock-premium-plus

~~The broad idea: Classify network data of ads and trackers using machine learning with the potential result of a plugin that can be run in a browser.~~

Updated idea: Develop a simple tool that 

1) Classifies a given url into **ad** or **not ad** and outputs the decision to the browser to **block ads**.
2) Decides if a given pcap file is **malware** and produces an **alert**.

Refer to Plan.pdf to see the proto-pipeline architecture.

  --> Common steps are Dataset input, preprocessing: outliers removal,formatting...
  
  --> Finding the best model step: outputs % of accuracy, set of 4-5 models is fine.
  
  --> Some processing steps should be separated due to differences in the datasets.
  
  --> Final output to be decided, it should have a company purpose and also show charts, graphs...


The issue: Classic ad blockers use static data to differentiate ads from "normal" traffic. Employing a behavioral approach may improve reliability.

Datasets we are using:

~~https://zenodo.org/records/10673857~~

https://huggingface.co/datasets/olafuraron/tracker-radar-ml/blob/main/README.md

## Dataset1

- **Name:** Tracker Radar ML
- **Author:** olafuraron (based on DuckDuckGo Tracker Radar)
- **Source:** https://huggingface.co/datasets/olafuraron/tracker-radar-ml
- **License:** [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/)
- **Local path:** `data/raw/dataset_us_train.parquet`
- **Modifications:** None.