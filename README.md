# Medical insurance charge estimator

**McGill University · INSY 674 · Assignment 2**

This Flask application estimates medical charges in US dollars for one sample profile. You can use the browser form or send JSON to the REST API. Both use the tuned random forest from Assignment 1. The saved pipeline includes the fitted encoder, so you can run the app without retraining.

https://dongxuan-liu.com/insy674/a2


## Run locally

Use Python 3.13. The project was tested with Python 3.13.9 and scikit-learn 1.7.2.

```bash
git clone https://github.com/Joannnnnnne/INSY674_A2.git
cd INSY674_A2
```

If you already have the files, open a terminal in the folder containing `app.py` and start here.

### Windows Command Prompt (CMD)

Create the environment once with Python 3.13. If you have Anaconda installed in your user folder, check its version first.

```cmd
"%USERPROFILE%\anaconda3\python.exe" --version
```

If it reports Python 3.13.x, run the following command.

```cmd
"%USERPROFILE%\anaconda3\python.exe" -m venv .venv
```

Alternatively, if Python 3.13 is installed through the Windows Python launcher, use `py -3.13 -m venv .venv` instead. Choose only one of these methods.

Activate the environment and check that the version is 3.13.x before installing the dependencies.

```cmd
.venv\Scripts\activate.bat
python --version
```

Install the pinned packages, run the seven tests and start Flask.

```cmd
python -m pip install -r requirements.txt
python -m unittest -v
python app.py
```

**Subsequent runs** only require the following command from the project directory.

```cmd
.venv\Scripts\python.exe app.py
```

**Troubleshooting a NumPy build error.** If the environment uses Python 3.15 and pip tries to compile NumPy 2.3.5, close the active shell and open a fresh CMD in the project directory. Rename the old environment with `ren .venv .venv-old` and repeat the setup with Python 3.13. Skip this step if your environment already uses 3.13 and the tests pass.

### macOS or Linux

```bash
python3.13 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python app.py
```

Open [http://127.0.0.1:5000/](http://127.0.0.1:5000/) and select **Estimate charges**. The default profile returns **$6,731.61**. Change Smoker to Yes and submit again to see **$19,735.60**. Use fictional profiles only. Press Ctrl+C in the terminal to stop the server.

## Prediction API

Send one JSON object to `POST /predict` with `Content-Type: application/json`. All six fields are required. The numeric limits follow the observed dataset ranges.

| Field | Type | Accepted values |
| --- | --- | --- |
| age | Integer | 18–64 |
| bmi | Number | 15.96–53.13 |
| children | Integer | 0–5 |
| sex | String | female, male |
| smoker | String | yes, no |
| region | String | northeast, northwest, southeast, southwest |

With Flask running, try this example in a second Windows Command Prompt.

```cmd
curl.exe -X POST http://127.0.0.1:5000/predict -H "Content-Type: application/json" -d "{\"age\":35,\"bmi\":26.5,\"children\":2,\"sex\":\"female\",\"smoker\":\"no\",\"region\":\"northwest\"}"
```

The equivalent PowerShell request is shown below.

```powershell
$body = '{"age":35,"bmi":26.5,"children":2,"sex":"female","smoker":"no","region":"northwest"}'
Invoke-RestMethod -Uri http://127.0.0.1:5000/predict -Method Post -ContentType 'application/json' -Body $body
```

A successful request returns HTTP 200 with the following JSON.

```json
{"predicted_charges":6731.61}
```

An age of 17 returns HTTP 400 with a field-specific message.

```json
{"error":"age must be an integer from 18 to 64."}
```

The API rejects missing or extra fields, invalid types and unknown categories (400), requests over 4 KiB (413) and unsupported content types (415). If the model is unavailable (503), restore the trusted `model.joblib` file and restart Flask. For prediction failures (500), check the server log and installed package versions.

## Model and evaluation

The [US Health Insurance Dataset](https://www.kaggle.com/datasets/teertha/ushealthinsurancedataset/data) contains 1,338 rows. After removing one duplicate, the Assignment 1 split kept 855 training, 214 calibration and 268 test records. The API returns point estimates, so calibration records remain separate.

The pipeline passes numeric inputs through unchanged and one-hot encodes the three categorical inputs. The random forest uses 100 trees, a maximum depth of 5, a minimum of 5 samples per leaf and random seed 42. Flask loads the pipeline once at startup.

| Metric | Assignment 1 | Rebuilt model |
| --- | ---: | ---: |
| Test MAE | $2,368.30 | $2,368.30 |
| Test RMSE | $4,240.40 | $4,240.40 |
| Test R² | 0.90 | 0.90 |

The comparison verifies reproducibility on the original split. Errors were larger for high-charge cases, with an MAE of about $2,990 for the 38 test cases above the training set’s 90th percentile. This classroom demonstration is unsuitable for individual insurance pricing.

## Tests and optional retraining

From the project directory, run the tests with the same Python environment used for Flask. On Windows, use `.\.venv\Scripts\python.exe` in place of `python` below.

```bash
python -m unittest -v
```

The seven tests in `test_app.py` check the form, sample responses, input boundaries, invalid profiles, HTTP errors, model failures and agreement with a fresh fit across all 268 test records.

To rebuild the pipeline from `insurance.csv`, run `python train.py`. The script checks the test metrics and verifies predictions after reloading the saved pipeline before replacing `model.joblib`. Restart Flask to use the new file.

## Project files

| File | Purpose |
| --- | --- |
| `app.py` | Flask routes, validation and prediction |
| `templates/index.html` | Interactive form and API requests |
| `model.joblib` | Fitted preprocessing and regression pipeline |
| `train.py` | Reproducible training and export |
| `insurance.csv` | Data for rebuilding and testing |
| `test_app.py` | Automated deployment tests |
| `requirements.txt` | Pinned Python dependencies |

