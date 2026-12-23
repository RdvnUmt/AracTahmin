# AracTahmin

Price prediction for used cars in Turkey. We collected the data ourselves: 44,536 listings from 21 brands on arabam.com. We then compared four models on it.

Gradient Boosting had the lowest error: **R² 0.964** with a median error of **6.7%**. In other words, for half of the cars in the test set, the prediction is within 6.7% of the asking price.

![Predictions of the four models on the test set](docs/tahminler.png)

*Each dot is a car in the test set. The closer it is to the line, the closer the prediction is to the actual price.*

## Results

Trained on 35,571 listings and measured on 8,893 listings the models had never seen.

| Model | Mean error (MAE) | RMSE | R² | Median error |
|---|---:|---:|---:|---:|
| Linear Regression | 145,626 TL | 202,674 TL | 0.888 | 13.8% |
| Random Forest | 73,772 TL | 116,122 TL | 0.963 | 6.7% |
| **Gradient Boosting** | **72,870 TL** | **114,270 TL** | **0.964** | **6.7%** |
| Neural network (average of 3 runs) | 73,215 TL | 116,541 TL | 0.963 | 6.8% |

- Linear Regression is clearly behind. Price does not fall linearly with age and mileage.
- The other three models are very close. The neural network's mean error varies between 71,904 and 73,939 TL from run to run, which is more than the gap between the three models. There is no clear winner among them.

All numbers come from [`train.py`](train.py): [`docs/sonuclar.json`](docs/sonuclar.json).

## What drives the price?

![Feature importance](docs/onem.png)

We shuffled the values of one feature at a time in the test set and measured how much worse the predictions became. Car age matters most, followed by brand, mileage and engine power.

## How it works

```text
arabam.com → scraper/ → Data/*.json → cleaning and preprocessing → 4 models → docs/
```

1. **Data collection:** Selenium first collects the listing links, then the details of each listing.
2. **Cleaning:** Ranges such as "1801 - 2000 cm3" become numbers. Text such as "3 boyalı, 1 değişen" (3 repainted, 1 replaced part) becomes two separate columns. Listings with identical features are removed so that they cannot leak into the test set.
3. **Preprocessing:** Missing numeric values are filled with the mean and scaled. Categorical columns are one-hot encoded. Both steps learn from the training set only.
4. **Models:** Random Forest and Gradient Boosting settings were chosen with `RandomizedSearchCV`. The neural network is a small Keras model with two hidden layers of 64 neurons.

In the notebook we also tried reducing the neural network to 8 bits: the model shrank from 204 KB to 21 KB, and the error on 100 samples rose by about 6%.

## Running it

Tested with Python 3.12.

```bash
git clone https://github.com/RdvnUmt/AracTahmin.git
cd AracTahmin
pip install -r requirements.txt

python train.py            # four models
python train.py --no-ann   # three models, without TensorFlow
```

The data is included in the repo, so you do not need to run the scraper. Data exploration and the parameter searches are in [`notebooks/fiyat_tahmini.ipynb`](notebooks/fiyat_tahmini.ipynb). The notebook and code comments are in Turkish.

```text
Data/        one JSON file per brand
docs/        results and charts
notebooks/   data exploration, parameter searches, model compression
scraper/     scripts that collect the links and listings
train.py     preprocessing, training and comparison
otobul_model.py  price model for the OtoBul listings site
models/      measurements of the OtoBul model
```

## Use in OtoBul

The model runs in [OtoBul](https://github.com/RdvnUmt/OtoBul), another project of ours: a listings site. On a car listing, it shows the estimated market value and how far the asking price is above or below it. It also suggests a price when you create a listing.

![Price estimate on an OtoBul listing page](https://raw.githubusercontent.com/RdvnUmt/OtoBul/main/docs/tahmin-ilan.jpg)

OtoBul's listing form does not ask for every feature (torque, dimensions, and repainted or replaced parts are missing). So [`otobul_model.py`](otobul_model.py) retrains the Gradient Boosting model using only the 12 fields in the form and saves it to `models/otobul_fiyat.joblib`:

```bash
python otobul_model.py
```

| | R² | MAE | Median error |
|---|---:|---:|---:|
| With all features (`train.py`) | 0.964 | 72,870 TL | 6.7% |
| With OtoBul's form fields only | 0.956 | 83,316 TL | 7.8% |

The loss is small because the features that matter most (age, brand, mileage, engine power, transmission) are all in the form. The model's measurements and the values it knows are in [`models/otobul_fiyat.json`](models/otobul_fiyat.json).

## Limitations

- **Expensive cars:** Prices were capped at 2.45 million TL, and about 5% of the listings are at that cap. This causes the vertical line on the right side of the charts. The model cannot be used for cars above this price.
- **Time:** Most listings are from November 2025. The model needs retraining as prices change.
- **Asking price:** The model learns what sellers ask for, not what cars actually sell for.
- **Model names are not used:** Names such as "A3" or "Corolla" were dropped because there are too many different values. Adding them is the first thing to try for better results.

## About the data

Seller names, listing titles, listing numbers and links were removed from the data, and location is kept only at province level. The data was collected for educational purposes. We have no affiliation with arabam.com.

## Team

Project for the YAP 470 course at TOBB ETÜ.

- [Rıdvan Umut Ünal](https://github.com/RdvnUmt)
- [Yusuf Mirza Çoban](https://github.com/MalumMRZ)
- [Taha Denizbek Tavlan](https://github.com/TahaTvln01)

License: [MIT](LICENSE)
