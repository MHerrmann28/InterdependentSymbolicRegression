# InterdependentSymbolicRegression

Official implementation of the framework and agents from the paper “Interdependent Symbolic Regression via Cooperative Dual-Agent Monte Carlo Tree Search with Graph Neural Network Guidance”.
Our approach is the first to formalize Interdependent Symbolic Regression (ISR) as an asymmetric problem and to propose a dedicated method for solving it. In ISR, the expressions to be discovered are coupled: one expression depends on the other, so they cannot be recovered independently and the roles of the two are not interchangeable.

## Pretrained models
We offer the pretrained models for the independent and dependent network.

The weights can be found here: https://huggingface.co/HerMorTU/InterdependentSymbolicRegression/tree/main

If you want to try the framework out, look at **fitfunc.py**. Before running, make sure to set the path in the conf/paths/weight_path to the provided checkpoints you downloaded.
The script can be run as
```
python3 -m fitfunc
```

## Dataset Generation
Before training, you need a dataset of equations. Here the steps to follow

### Raw training dataset generation
The equation generator scripts are based on [[NeuralSymbolicRegressionThatScales](https://https://github.com/SymposiumOrganization/NeuralSymbolicRegressionThatScales)]
First, you need to create the independent dataset, configure the dataset_configuration.json file:
```
{
    "max_len": 20, #Maximum length of an equation
    "operators": "add:10,mul:10,sub:5,div:5,sqrt:4,pow2:4,pow3:2,pow4:1,pow5:1,ln:4,exp:4,sin:4,cos:4,tan:4,asin:2", #Operator unnormalized probability
    "max_ops": 5, #Maximum number of operations
    "rewrite_functions": "", #Not used, leave it empty
    "variables": ["x_1"], #Variable names, only use x_1 here
    "eos_index": 1,
    "pad_index": 0
}
```

Run the script as follows
```
python3 -m Utils.nesymres.data.dataset.dataset_creation.dataset_creation  --number_of_equations NumberOfEquations --no-debug #Replace NumberOfEquations with the number of equations you want to generate
```

Second, you need to create the dependent dataset, configure the dataset_configuration.json file:
```
{
    "max_len": 20, #Maximum length of an equation
    "operators": "add:10,mul:10,sub:5,div:5,sqrt:4,pow2:4,pow3:2,pow4:1,pow5:1,ln:4,exp:4,sin:4,cos:4,tan:4,asin:2", #Operator unnormalized probability
    "max_ops": 5, #Maximum number of operations
    "rewrite_functions": "", #Not used, leave it empty
    "variables": ["x_0", x_1"], #Variable names, only use x_1 here
    "eos_index": 1,
    "pad_index": 0
}
```

Run the script as follows (make sure to set the **--mode** flag to **dual**)
```
python3 -m Utils.nesymres.data.dataset.dataset_creation.dataset_creation --mode dual --number_of_equations NumberOfEquations --no-debug #Replace NumberOfEquations with the number of equations you want to generate
```

After this commands you will have two folders named **data/single/raw_data/NumberOfEquations** and **data/dual/raw_data/NumberOfEquations** containing .h5 files. By default, each of this h5 files contains a maximum of 5e4 equations. 

### Raw test dataset generation
This step is optional. You can skip it if you want to use our test set used for the paper (located in **test_set/nc.csv**).
Use the same commands as before for generating two validation datasets. All equations in this dataset will be remove from the training dataset in the next stage, 
hence this validation dataset should be **small**. For our paper both constisted of 150 equations.

```
#Code for generating a 150 independent equation dataset 
python3 -m Utils.nesymres.data.dataset.dataset_creation.dataset_creation --number_of_equations 150 --no-debug #This code creates a new folder data/single/raw_datasets/150

#Code for generating a 150 dependent equation dataset 
python3 -m Utils.nesymres.data.dataset.dataset_creation.dataset_creation --mode dual --number_of_equations 150 --no-debug #This code creates a new folder data/dual/raw_datasets/150
```

If you want, you can convert the newly created validation datasets in a csv format. 
To do so, run:
```
#Code for generating a independent equation csv file 
python3 -m Utils.nesymres.data.dataset.csv_handling.dataload_format_to_csv raw_test_path=data/single/raw_datasets/150

#Code for generating a 150 dependent csv file 
python3 -m Utils.nesymres.data.dataset.csv_handling.dataload_format_to_csv raw_test_path=data/dual/raw_datasets/150 mode=dual
```

This commands will create two csv files named test_nc.csv (equations without constants) and test_wc.csv (equation with constants) in the test_set folder per equation type (independent and dependent).

### Remove test and numerical problematic equations from the training dataset 
The following steps will remove the validation equations from the training set and remove equations that are always nan, inf, etc.
For the indepenent dataset use:
* `path_to_data_folder=data/single/raw_datasets/100000`  if you have created a 100K dataset
* `path_to_csv=test_set/single/test_nc.csv` if you have created 150 equations for validation. If you want to use the one in the paper replace it with `nc.csv`
For the dependent dataset use:
* `path_to_data_folder=data/dual/raw_datasets/100000`  if you have created a 100K dataset
* `path_to_csv=test_set/dual/test_nc.csv` if you have created 150 equations for validation. If you want to use the one in the paper replace it with `nc.csv`
* `mode=dual`

Run the following for both, the independent and dependent, datasets:
```
python3 -m Utils.nesymres.data.dataset.dataset_creation.filter_from_already_existing --data_path path_to_data_folder --csv_path path_to_csv --mode mode #You can leave csv_path empty if you do not want to create a validation set
python3 -m Utils.nesymres.data.dataset.dataset_creation.apply_filtering --data_path path_to_data_folder 
```
You should now have a folder named data/single/datasets/100000 and data/dual/datasets/100000. This will be the training folders.

### Raw validation dataset generation
In order to validate the final model and compare it against the baseline, it is necessary to generate a deterministic validation dataset.
To do so, first run the script:
```
python3 -m Utils.nesymres.data.dataset.csv_handling.convert_csv_to_dataload_format --folder_csv test_set/single/
python3 -m Utils.nesymres.data.dataset.csv_handling.convert_csv_to_dataload_format --folder_csv test_set/dual/ --mode dual 
```
This will convert the test_wc.csv file into the dataloader format. If you want to use our test_sets, please rename the .csv file in the single and dual folder to **test_wc.csv**. 

Afterwards run:
```
python3 -m Utils.nesymres.data.dataset.csv_handling.find_domainpairs
```

The final validation datasets are stored in test_set/validation.

## Training
Once you have created your training and validation datasets, you are ready to start training the networks. The training is devided into two phases:
* P1: Training of the networks policy head
* P2: Training of the networks value head 

### Training Policy Heads
First, make sure that the training and validation dataset paths are correctly set in conf/paths/folder_path.yaml.

To train the independent network policy head run the script
```
python3 -m src.pretrain.P1.single_pretrain
```
To train the dependent network policy head run the script
```
python3 -m src.pretrain.P1.dual_pretrain
```
The neural network checkpoints will be saved in the **checkpoints** folder, as well as the visualization of the training loss in the **checkpoints/results** folder.

### Training Value Heads
Before training the value head of the networks, it is necessary to create dedicated training and validation datasets with rewards for each network.
This is done by running multiple instances in parallel, to create more data in the same amount of time. The default is set to 1. If you want more workers, change the number of n_workers and n_nn in the conf/mcts/workers.yaml file. Currently, each worker requires its own neural network instance, so make sure to set n_workers and n_nn to the same value!
In order to define how many reward trajectories should be created per sample, set the **beam_size** property in the conf/training/p2/generate.yaml file. The default value is 8. For our networks we used a beamsize of 64 for the independent data and 8 (=8x8=64) for the dependent data generation.
Also make sure the neural networks use the weights of phase P1 by setting the paths in the conf/paths/weight_path.yaml file.
This will create multiple .h5 files holding the generated trajectories. By default, each of these h5 files contains a maximum of 1e4 trajectories. 

Run the script as follows to create the independent datasets:
```
python3 -m src.pretrain.P2.generate_data.generate
```
Run the script as follows to create the independent datasets:
```
python3 -m src.pretrain.P2.generate_data.generate couple_mode=dual
```
This will create the validation dataset first, followed by the training dataset. Both are stored in the data/couple_mode/P2 folders, where couple_mode=single for the independent and couple_mode=dual for the dependet datasets.

After generating the reward trajectories, you can start training the networks value head.
For the independent network run:
```
python3 -m src.pretrain.P2.single_reward_pretrain
```
For the dependent network run:
```
python3 -m src.pretrain.P2.dual_reward_pretrain
```
The neural network checkpoints will be saved in the **checkpoints** folder, as well as the visualization of the training loss in the **checkpoints/results** folder.

## MCTS Hyperparameter Finetuning
Before starting to tune the MCTS hyperparameters, make sure to set the weights of the neural networks to the checkpoints of phase P2 in the conf/paths/weight_path.yaml file.
On default, 500 sample points will be used. To change this, edit the max_number_of_points entries in the conf/finetune.yaml file.
Afterwards, run the script
```
python3 -m src.finetune.dual_hyperparameter
```
On default, all paramaters are tuned. If you want specific parameters to be fixed and not tuned, adapt the conf/finetune.yaml file by setting the corresponding parameter from True to False in the **tune** section. Instead of tuning, the default value defined in conf/mcts/mcts.yaml will be used.
The results of the hyperparameter search will be stored in HPSearches/all/mcts_finetune.sql on default.

## Final Model Validation
After training and finetuning, the model is ready to be validated. Therefore, we supply you with a validation script, that can be run as follow:
```
python3 -m src.validate_model
```
Make sure to set your hyperparameters according to your finetuning stage in the conf/mcts/mcts.yaml file. If you want to use our proposed hyperparameters, you don't need to change anything.
Additionally, make sure that the correct checkpoints are defined in the conf/paths/weight_path.yaml file!
To change the domain type of the two sampled expressions you can use one of the following settings in the conf/validation.yaml in the entry **domain**.
* same (identical sample domains for both expressions)
* overlap (sample domains overlap by 20%)
* disjoint (sample domains have a gap of 20%)

It is also possible to run the sequential nesymres baseline with this script. Therefore, change the **model** entry in the conf/validation.yaml file from **dual_mcts** to **nesymres**. Also make sure that the additional configs and weights required are correctly defined in the nesymres entry of the config (they can be downloaded from [[NeuralSymbolicRegressionThatScales](https://https://github.com/SymposiumOrganization/NeuralSymbolicRegressionThatScales)]).

## API Integration
Besides running **fitfunc.py** directly, the framework can be used as a service through an HTTP API (FastAPI).
This makes it easy to call ISR from other programs or containers, e.g. an MCP server running in its own Docker container.

A single fit can take several minutes, so the API works asynchronously:
you submit a fit job, get back a job id right away, and then poll that id until the job is finished.

### Starting the API
Download the pretrained checkpoints first (see [Pretrained models](#pretrained-models)) and put them in the **checkpoints** folder.

Locally (from the repository root):
```
uvicorn server.app:app --host 0.0.0.0 --port 8000 --workers 1
```

With Docker (requires the NVIDIA Container Toolkit for GPU support):
```
docker build -f docker/Dockerfile -t isr-api .
docker run --rm --gpus all --shm-size=2g -p 8000:8000 \
    -v "$(pwd)/checkpoints:/isr/checkpoints:ro" \
    isr-api
```
The checkpoints are not part of the image. They are mounted read-only at runtime.

Loading the neural networks takes some time after startup. The API accepts jobs once `GET /ready` returns 200.
Interactive documentation (Swagger UI) is available at http://localhost:8000/docs.

**Important:** always run exactly one uvicorn worker (`--workers 1`). Jobs are kept in memory, so with several workers a job created by one worker would be unknown to the others.

### Endpoints
| Method | Path | Description |
|---|---|---|
| POST | `/v1/fits` | Submit a fit job. Returns `202` with the job id and a `Location` header |
| GET | `/v1/fits/{job_id}` | Get the job's state, and its result once it is done |
| GET | `/health` | Liveness: is the fit worker process alive? |
| GET | `/ready` | Readiness: are the networks loaded and is the API ready for jobs? |

### Example
Submit a job. `points_ind` and `points_dep` each have shape `[2, N]`: row 0 holds the inputs, row 1 the outputs.
* `points_ind`: samples of the independent expression, `x` and `f(x)`
* `points_dep`: samples of the dependent expression, `x'` and `g(x', f(x'))`
```
curl -X POST http://localhost:8000/v1/fits \
     -H "Content-Type: application/json" \
     -d '{"points_ind": [[1.0, 2.0, 3.0], [1.0, 2.0, 3.0]],

```
Response (`202 Accepted`):
```
{"job_id": "3f2a9c...", "state": "queued"}
```
Poll the job:
```
curl http://localhost:8000/v1/fits/3f2a9c...
```
Once the job is done:
```
{
  "job_id": "3f2a9c...",
  "state": "done",
  "created_at": ..., "started_at": ..., "finished_at": ...,
  "result": {
    "combined": {"f": "x_1", "g": "4.306*x_0 - x_1", "nrmse": 2e-14},
    "mcts":     {...},
    "rollout":  {...}

  "error": null
}
```
`combined`, `mcts` and `rollout` are the best solutions found by the different search strategies. Each one may be `null` if that strategy found no solution.
In `f`, `x_1` is the input variable. In `g`, `x_0` is the value of `f`.

### Job states
`queued` → `running` → `done` | `failed`

Jobs run one at a time in submission order. A failed job contains a short error message in `error`.
Finished jobs are deleted after a configurable time (default: 1 hour).

### Error codes
| Code | Meaning |
|---|---|
| 404 | Unknown job id, or the job has already been deleted |
| 413 | Too many points in the request |
| 422 | Invalid request (wrong shape, NaN/inf values, unknown fields) |
| 503 | Queue full or worker not ready; retry after the time in the `Retry-After` header |

### Configuration
The API is configured through environment variables (with Docker: `-e NAME=value`):

| Variable | Default | Description |
|---|---|---|
| `ISR_MAX_QUEUED_JOBS` | 20 | Maximum number of unfinished jobs |
| `ISR_MAX_POINTS` | 10000 | Maximum number of points per request |
| `ISR_JOB_TTL_SECS` | 3600 | How long finished jobs are kept |
| `ISR_SHUTDOWN_TIMEOUT_SECS` | 30 | Time the worker gets to shut down cleanly |
| `ISR_HYDRA_OVERRIDES` | – | Space-separated Hydra overrides, e.g. `"termination.max_time=60"` |
| `ISR_LOG_LEVEL` | INFO | Log level |

The search hyperparameters are the same ones used by **fitfunc.py** (conf/fitfunc.yaml).
