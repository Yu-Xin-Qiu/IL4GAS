

import torch.nn.functional as F
from torch_geometric.loader import DataLoader
from sklearn.metrics import r2_score,mean_absolute_error, mean_squared_error
import yaml
import numpy as np
import torch
import time
import math
import pandas as pd
from model import ILBERT_T_P,AttentiveFP,ILGNN
from dataset import SMILES_dataset,Graph_dataset
import random
from torch.utils.data import Subset
from sklearn.model_selection import KFold


def setup_seed(seed):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)
    torch.backends.cudnn.deterministic = True




def train(model, loader, optimizer):
    model.train()
    loss_all = []
    all_predictions = []
    all_targets = []


    with torch.set_grad_enabled(True):
        for datas,label,_,_,_ in loader:
            optimizer.zero_grad()
            if config['model_type'] == 'tf':
                data = [data.to(device) for data in datas]
                label = label.to(device)
                label = normalizer.norm(label)
                output = model(data)

            elif config['model_type'] == 'gnn':
                datas,label = datas.to(device),label.to(device)
                label = normalizer.norm(label)
                output = model(datas)

            label = torch.squeeze(normalizer.denorm(label))
            output = torch.squeeze(normalizer.denorm(output))
            loss = F.mse_loss(output, label)

            loss.backward()
            optimizer.step()

            loss_all.append(loss.item())
            all_predictions.append(output.detach().cpu())
            all_targets.append(label.detach().cpu())



    all_predictions = torch.cat([pred for pred in all_predictions if pred.dim() > 0], dim=0)
    all_targets = torch.cat([target for target in all_targets if target.dim() > 0], dim=0)

    mae_all = F.l1_loss(all_predictions, all_targets).item()
    r2_all = r2_score(all_predictions.numpy(), all_targets.numpy())
    mse_all = F.mse_loss(all_predictions, all_targets).item()

    loss = np.average(loss_all)
    mae = mae_all
    r2 = r2_all
    rmse = math.sqrt(mse_all)

    return loss, mae, r2, rmse

class Normalizer(object):
    """Normalize a Tensor and restore it later. """

    def __init__(self, tensor):
        """tensor is taken as a sample to calculate the mean and std"""
        self.mean = torch.mean(tensor)
        self.std = torch.std(tensor)

    def norm(self, tensor):
        return (tensor - self.mean) / self.std

    def denorm(self, normed_tensor):
        return normed_tensor * self.std + self.mean

    def state_dict(self):
        return {'mean': self.mean,
                'std': self.std}

    def load_state_dict(self, state_dict):
        self.mean = state_dict['mean']
        self.std = state_dict['std']


def evaluate_dataset(model, dataset, fold,shuffle,name, save=False):
    model.eval()
    loader = DataLoader(dataset, batch_size=config['batch_size'], shuffle=shuffle)

    y, pred,smi,T,P = [],[],[],[],[]


    with torch.no_grad():
        for datas, label,smiles,t,p in loader:

            if config['model_type'] == 'tf':
                data = [data.to(device) for data in datas]
                label = label.to(device)
                label = normalizer.norm(label)
                output = model(data)

            elif config['model_type'] == 'gnn':
                datas,label = datas.to(device),label.to(device)
                label = normalizer.norm(label)
                output = model(datas)

            label = normalizer.denorm(label)
            output = normalizer.denorm(output)

            y.extend(label.detach().cpu().numpy())
            pred.extend(output.detach().cpu().numpy())
            smi.extend(smiles)

            T.extend(t.detach().cpu().numpy())
            P.extend(p.detach().cpu().numpy())


    y, pred = np.array(y).flatten(), np.array(pred).flatten()
    mae = mean_absolute_error(y, pred)
    rmse = np.sqrt(mean_squared_error(y, pred))
    r2 = r2_score(y, pred)
    mse = mean_squared_error(y, pred)

    if save:
        df = pd.DataFrame({'Experimental Value': y, 'Predicted Value': pred, 'SMILES': smi, 'T': T, 'P': P})
        df.to_csv(f'training_results/fold_{fold + 1}_predictions_{name}.csv', index=False)

    return mae, rmse, r2, mse


def calculate_metrics(csv_path):

    data = pd.read_csv(csv_path)
    experimental_values = []
    predicted_values = []

    for i in range(0, len(data), 10):
        predicted_value = data['Predicted Value'][i:i+10]
        experimental_value = data['Experimental Value'][i:i+10]

        if len(set(experimental_value)) == 1:
            experimental_value = experimental_value.sample(n=1).values[0]
        else:
            print("Error: Experimental values are not the same in this group!")
            continue

        predicted_value_mean = np.mean(predicted_value)
        experimental_values.append(experimental_value)
        predicted_values.append(predicted_value_mean)

    mae = mean_absolute_error(experimental_values, predicted_values)
    rmse = np.sqrt(mean_squared_error(experimental_values, predicted_values))
    r2 = r2_score(experimental_values, predicted_values)
    return mae, rmse, r2



def cross_validation(train_dataset,config,df,num_folds):

    results = {'time': [], 'train_loss': [], 'train_r2': [], 'valid_mae': [], 'valid_rmse': [], 'valid_r2': [],'test_mae': [], 'test_rmse': [], 'test_r2': []}
    kf = KFold(n_splits=num_folds, shuffle=True, random_state=config['seed'])
    indices = df[config['split by']].unique()

    for fold, (train_index, test_index) in enumerate(kf.split(indices)):

        train_indices = indices[train_index]
        test_indices = indices[test_index]
        print(len(train_indices),len(test_index))


        train_dataset_new = Subset(train_dataset, [i for i, idx in enumerate(df[config['split by']]) if idx in train_indices])
        valid_dataset = Subset(train_dataset, [i for i, idx in enumerate(df[config['split by']]) if idx in test_indices])


        # print("Fold:", fold + 1)
        # print("Train dataset size:", len(train_dataset_new))
        # print("Test dataset size:", len(valid_dataset))


        if config['model_type'] == 'tf':
            model = ILBERT_T_P(**config["transformer"]).to(device)
        elif config['model_type'] == 'gnn':
            model = ILGNN(**config["gat"]).to(device)

        if config['Load pretrained model']== True:
            print('Load pretrained model!')
            state_dict = torch.load("model_weight/test_best_model_gnn.pth", map_location=device)
            model.load_state_dict(state_dict, strict=False)

        # if config['Freeze']== True:
        #     for param in model.roberta.parameters():
        #         param.requires_grad = False

        optimizer = torch.optim.Adam(filter(lambda p: p.requires_grad, model.parameters()), lr=config['init_lr'], weight_decay=config['weight_decay'])


        lr_scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', patience=config['lr_decay_patience'],
                                                                factor=config['lr_decay_factor'], min_lr=config['min_lr'])

        train_loader_new = DataLoader(train_dataset_new, batch_size=config['batch_size'], shuffle=True)


        best_valid_mae = float("inf")
        best_train_loss = float('inf')
        best_train_r2=0
        best_valid_rmse=float('inf')
        best_valid_r2=0
        early_stopping_count = 0
        epoch_times = []

        for epoch in range(1, config['epochs'] + 1):
            start_time = time.time()

            model.train()
            train_loss, _, train_r2, _ = train(model, train_loader_new, optimizer)

            if config['DA']== False:
                model.eval()
                valid_mae, valid_rmse, valid_r2, _ = evaluate_dataset(model,valid_dataset ,fold,name='val',shuffle=False,save=True)
            else:
                model.eval()
                _, _, _, _ = evaluate_dataset(model,valid_dataset ,fold,name='val',shuffle=False,save=True)
                valid_mae, valid_rmse, valid_r2 = calculate_metrics(f'training_results/fold_{fold + 1}_predictions_val.csv')

            end_time = time.time()
            epoch_time = end_time - start_time
            epoch_times.append(epoch_time)
            # print(f"Epoch{epoch:3d},Time:{epoch_time:.2f}s,TrainLoss:{train_loss:.6f},TrainR2:{train_r2:.6f},ValidMAE:{valid_mae:.6f},ValidRMSE:{valid_rmse:.6f},ValidR2:{valid_r2:.6f}")


            if train_r2>0:

                if valid_rmse < best_valid_rmse:
                    best_train_loss = train_loss
                    best_train_r2 = train_r2
                    best_valid_mae = valid_mae
                    best_valid_rmse = valid_rmse
                    best_valid_r2 = valid_r2
                    torch.save(model.state_dict(), f'model_weight/fold_{fold + 1}_best_model.pth')

                    early_stopping_count = 0
                else:
                    early_stopping_count += 1


                if early_stopping_count >= config["early_stop_patience"]:
                    print(f"/nEarly stopping at epoch {epoch + 1}")
                    break

            lr_scheduler.step(valid_rmse)

            current_lr = lr_scheduler.get_last_lr()
            # print(f'Epoch {epoch}: Learning rate = {current_lr}')

        average_epoch_time = sum(epoch_times) / len(epoch_times)
        model.load_state_dict(torch.load(f'model_weight/fold_{fold+1}_best_model.pth'))
        test_mae, test_rmse, test_r2,_= evaluate_dataset(model, valid_dataset, fold,shuffle=False,name='test',save=True)

        results['test_mae'].append(test_mae)
        results['test_rmse'].append(test_rmse)
        results['test_r2'].append(test_r2)

        if config['DA'] == True:
            mae, rmse, r2 = calculate_metrics(f'training_results/fold_{fold + 1}_predictions_test.csv')
            print(f'Best_Epoch:{epoch - early_stopping_count}, Average epoch time: {average_epoch_time:.2f}s,Train_Loss: {best_train_loss:.6f}, Train_R2: {best_train_r2:.6f},Valid_MAE: {best_valid_mae:.6f}, Valid_RMSE: {best_valid_rmse:.6f}, Valid_R2: {best_valid_r2:.6f},Test_MAE: {mae:.6f}, Test_RMSE: {rmse:.6f}, Test_R2: {r2:.6f}')

        else:
            print(f'Best_Epoch:{epoch - early_stopping_count}, Average epoch time: {average_epoch_time:.2f}s,Train_Loss: {best_train_loss:.6f}, Train_R2: {best_train_r2:.6f},Valid_MAE: {best_valid_mae:.6f}, Valid_RMSE: {best_valid_rmse:.6f}, Valid_R2: {best_valid_r2:.6f},Test_MAE: {test_mae:.6f}, Test_RMSE: {test_rmse:.6f}, Test_R2: {test_r2:.6f}')



    final_data = pd.DataFrame(columns=['Experimental Value', 'Predicted Value'])

    if config['DA'] == True:

        for i in range(1, num_folds+1):
            filename = f"training_results/fold_{i}_predictions_test.csv"
            df = pd.read_csv(filename)
            grouped_df = df.groupby(df.index // 10)
            group_data_list = []
            for _, group_data in grouped_df:
                experimental_value = group_data['Experimental Value'].iloc[0]
                mean_predicted_value = group_data['Predicted Value'].mean()
                group_data_list.append({'Experimental Value': experimental_value, 'Predicted Value': mean_predicted_value})

            final_data = pd.concat([final_data.dropna(), pd.DataFrame(group_data_list)], ignore_index=True)

        mae = mean_absolute_error(final_data['Experimental Value'], final_data['Predicted Value'])
        rmse = np.sqrt(mean_squared_error(final_data['Experimental Value'], final_data['Predicted Value']))
        R2 = r2_score(final_data['Experimental Value'], final_data['Predicted Value'])


    else:
        df = pd.DataFrame()
        for i in range(1, num_folds+1):
            filename = f"training_results/fold_{i}_predictions_test.csv"
            fold_df = pd.read_csv(filename)
            df = pd.concat([df, fold_df])

        mae = mean_absolute_error(df['Experimental Value'], df['Predicted Value'])
        rmse = np.sqrt(mean_squared_error(df['Experimental Value'], df['Predicted Value']))
        R2 = r2_score(df['Experimental Value'], df['Predicted Value'])

    print('/n')
    print(mae,rmse,R2)

    return R2



if __name__ == "__main__":
    
    config = yaml.load(open("config.yaml", "r", encoding="utf-8"), Loader=yaml.FullLoader)

    setup_seed(config['seed'])
    print(config)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print('running on:',device)
    print('---loading dataset---')

    if config['task'] == 'CO2':
        target = 'ln(x_CO2)'
        print('#--------------------------#')
        print('Training on CO2')
        print('#--------------------------#')

        df_train = pd.read_csv("data/unique_CO2_data_NEW.csv")

    elif config['task'] == 'N2':
        target = 'ln(x_N2)'
        print('#--------------------------#')
        print('Training on N2')
        print('#--------------------------#')

        df_train = pd.read_csv("data/unique_N2_data.csv")
    elif config['task'] == 'N2O':
        target = 'ln(x_N2O)'
        print('#--------------------------#')
        print('Training on N2O')
        print('#--------------------------#')

        df_train = pd.read_csv("data/unique_N2O_data.csv")
    elif config['task'] == 'NH3':
        target = 'ln(x_NH3)'
        print('#--------------------------#')
        print('Training on NH3')
        print('#--------------------------#')

        df_train = pd.read_csv("data/unique_NH3_data.csv")

    elif config['task'] == 'H2':
        target = 'ln(x_H2)'
        print('#--------------------------#')
        print('Training on H2')
        print('#--------------------------#')

        df_train = pd.read_csv("data/unique_H2_data.csv")

    elif config['task'] == 'CH4':
        target = 'ln(x_CH4)'
        print('#--------------------------#')
        print('Training on CH4')
        print('#--------------------------#')
        df_train = pd.read_csv("data/unique_CH4_data.csv")



    elif config['task'] == 'H2S':
        target = 'ln(x_H2S)'
        print('#--------------------------#')
        print('Training on H2S')
        print('#--------------------------#')

        df_train = pd.read_csv("data/H2S/unique_H2S_data.csv")


    elif config['task'] == 'C2H6':
        target = 'ln(x_C2H6)'
        print('#--------------------------#')
        print('Training on C2H6')
        print('#--------------------------#')

        df_train = pd.read_csv("data/unique_C2H6_data.csv")


    elif config['task'] == 'SO2':
        target = 'ln(x_SO2)'
        print('#--------------------------#')
        print('Training on SO2')
        print('#--------------------------#')

        df_train = pd.read_csv("data/unique_SO2_data.csv")
    elif config['task'] == 'O2':
        target = 'ln(x_O2)'
        print('#--------------------------#')
        print('Training on O2')
        print('#--------------------------#')

        df_train = pd.read_csv("data/O2/unique_O2_data.csv")

    else:
        print("Invalid Downstream Task!")


    if config['model_type'] == 'tf':
        from ILtokenizer import SMILES_Atomwise_Tokenizer
        tokenizer = SMILES_Atomwise_Tokenizer('vocab.txt')
        train_dataset = SMILES_dataset(df = df_train, tokenizer = tokenizer,target=target)


    elif config['model_type'] == 'gnn':
        train_dataset = Graph_dataset(df = df_train, target=target)

    loader = DataLoader(train_dataset, batch_size=config['batch_size'], shuffle=False)

    labels = []
    for data,label,_,_,_ in loader:
        labels.append(label)
    labels = torch.cat(labels)
    normalizer = Normalizer(labels)
    print(normalizer.mean, normalizer.std, labels.shape)



    cross_validation(train_dataset, config, df_train,config['k'])
