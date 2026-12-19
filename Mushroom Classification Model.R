library(tidyverse)
library(h2o)
library(dplyr)
library(inspectdf)

library(readr)
raw <- read_delim("C:/Users/Orbit/Downloads/bank.csv", 
                  delim = ";", escape_double = FALSE, trim_ws = TRUE)
View(raw)

raw %>% summary()
raw %>% glimpse()
raw %>% select(y) %>% count()
raw %>% inspect_na()


h2o.init()

raw <- raw %>% 
  mutate(across(where(base ::is.character),as.factor))

raw <- raw %>% select(-previous)

target <- 'y'
features <- raw %>% select(-target) %>% names()

h2o_data <- raw %>% as.h2o()
splits <- h2o.splitFrame(data = h2o_data,ratios = 0.8,seed = 123)
train <- splits[[1]]
test <- splits[[2]]

names(h2o_data)



model <- h2o.automl(
  x = features,
  y = target,
  training_frame = train,
  nfolds = 5,
  max_runtime_secs = 120,
  sort_metric = 'AUC'
)

model@leaderboard %>% as.data.frame() %>% select()

leader <- model@leader
perf <- h2o.performance(leader,newdata = test)
h2o.auc(perf)
h2o.auc(leader, train = TRUE) 
f1_tbl <- h2o.F1(perf)


best_thr <- h2o.find_threshold_by_max_metric(perf, 'f1')
auc <- h2o.auc(perf)
gini <- 2 * auc - 1
acc <- h2o.accuracy(perf, thresholds = best_thr)
h2o.confusionMatrix(perf, thresholds = best_thr)

plot(perf, type = 'roc')
library(ggplot2)

roc_df <- data.frame(
  FPR = h2o.fpr(perf)$fpr,
  TPR = h2o.tpr(perf)$tpr
)

ggplot(roc_df, aes(x = FPR, y = TPR)) +
  geom_line(color = "blue", linewidth = 1) +
  geom_abline(linetype = "dashed", color = "gray") +
  labs(title = paste("ROC Curve (AUC =",base :: round(auc, 3), ")"),
       x = "False Positive Rate",
       y = "True Positive Rate") +
  theme_minimal()
