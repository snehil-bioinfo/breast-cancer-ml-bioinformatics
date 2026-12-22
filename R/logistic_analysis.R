# Parallel logistic-regression analysis in base R.
# Run from the repository root AFTER `python src/analysis.py`:
#   source("R/logistic_analysis.R")
# Uses the same train/test split as the Python analysis (data/split_indices.csv).

dat   <- read.csv("data/wdbc.csv", stringsAsFactors = FALSE)
split <- read.csv("data/split_indices.csv", stringsAsFactors = FALSE)
stopifnot(nrow(dat) == nrow(split))

dat$malignant <- as.integer(dat$diagnosis == "Malignant")   # positive class = malignant
features <- setdiff(names(dat), c("diagnosis", "malignant"))

train <- dat[split$split == "train", ]
test  <- dat[split$split == "test", ]

# Standardise using training-set mean and SD only (no information from the test set)
mu <- sapply(train[features], mean)
sdv <- sapply(train[features], sd)
scale_with <- function(d) as.data.frame(sweep(sweep(d[features], 2, mu, "-"), 2, sdv, "/"))
train_s <- cbind(scale_with(train), malignant = train$malignant)
test_s  <- scale_with(test)

# The classes are almost linearly separable, so glm() may warn about fitted
# probabilities of 0 or 1; the warnings are expected and do not stop the fit.
fit <- suppressWarnings(glm(malignant ~ ., data = train_s, family = binomial(),
                            control = glm.control(maxit = 200)))

prob <- suppressWarnings(predict(fit, newdata = test_s, type = "response"))
pred <- as.integer(prob >= 0.5)
y    <- test$malignant

tp <- sum(pred == 1 & y == 1); fp <- sum(pred == 1 & y == 0)
fn <- sum(pred == 0 & y == 1); tn <- sum(pred == 0 & y == 0)
accuracy  <- (tp + tn) / length(y)
precision <- tp / (tp + fp)
recall    <- tp / (tp + fn)
f1        <- 2 * precision * recall / (precision + recall)

# ROC-AUC via the rank (Mann-Whitney) formula
r   <- rank(prob)
auc <- (sum(r[y == 1]) - sum(y == 1) * (sum(y == 1) + 1) / 2) / (sum(y == 1) * sum(y == 0))

out <- c(
  "R logistic regression (base R glm), hold-out test set",
  sprintf("Train n = %d | Test n = %d", nrow(train), nrow(test)),
  sprintf("Confusion matrix (positive = malignant): TP=%d FP=%d FN=%d TN=%d", tp, fp, fn, tn),
  sprintf("Accuracy  : %.4f", accuracy),
  sprintf("Precision : %.4f", precision),
  sprintf("Recall    : %.4f", recall),
  sprintf("F1        : %.4f", f1),
  sprintf("ROC-AUC   : %.4f", auc)
)
dir.create("results", showWarnings = FALSE)
writeLines(out, "results/r_logistic_metrics.txt")
cat(out, sep = "\n")
