import os
import time
import json
import torch
import argparse
import random
import numpy as np

from torch.utils.tensorboard import SummaryWriter


from Environment.environment import Factory
from Environment.data import DataGenerator
from Environment.utils import calculate_total_weighted_tardiness, calculate_average_workload_deviation
from Agent.Agent1.heuristic import BSHeuristic
from Agent.Agent2.heuristic import BAHeuristic
from Agent.Agent3.heuristic import BLHeuristic
from Agent.Agent1.ppo import Agent1
from Agent.Agent2.ppo import Agent2
from Train.SARL.validate import evaluate


class Config():
    # parser = argparse.ArgumentParser(description="2025_MAS_KSOE")
    def __init__(self):
        self.params = dict()
        self.params["no_vessl"] = True
        self.params['no_cuda'] = False
        self.params['no_record'] = False
        self.params['no_communication'] = True
        self.params['no_spatial_arrangement'] = True
    
        self.params["seed"] = 42
        self.params["use_pretraining"] = False
        self.params["pretrained_model_path_agent1"] = None
        self.params["pretrained_model_path_agent2"] = "C:\\SNU EnSite\\2025_MAS_KSOE\\output\\train\\SARL\\LSR-RL-None\\20250808_15h_11m_38s\\model\\episode-1400.pt"

        self.params["num_blocks"]=200
        self.params["time_horizon"]=30
        self.params["use_fixed_time_horizon"] = True
        self.params["iat_avg"] = 0.1
        self.params["buffer_avg"] = 1.5
        self.params["weight_factor"] = 0.7
        self.params["bay_data_path"] = "./input/configurations/bay_data.xlsx"
        self.params["block_data_path"] = "./input/configurations/block_data.xlsx"  # block data
        self.params["val_dir"]="./input/validation/"  # directory where the validation data are stored
    
        self.params["algorithm_agent1"]=None  # agent1
        self.params["algorithm_agent2"]="RL"  # agent2
        self.params["algorithm_agent3"]=None  # agent2
    
        self.params["embed_dim"]=64  # node embedding dimension
        self.params["num_heads"]=4  #multi-head attention in HGT layers
        self.params["num_HGT_layers"]=2
        self.params["num_actor_layers"]=2
        self.params["num_critic_layers"]=2
    
        self.params["reward_weight"] = (0.5, 0.5)
        self.params["num_episodes"]=10000
        self.params["lr"]=0.0001
        self.params["lr_decay"]=1.0
        self.params["lr_step"]=100
        self.params["gamma"]=0.98
        self.params["lmbda"]=0.95
        self.params["eps_clip"]=0.1
        self.params["K_epoch"]=3
        self.params["T_horizon"]=40
        self.params["P_coeff"]=1
        self.params["V_coeff"]=0.5
        self.params["E_coeff"]=0.01
        self.params['use_value_clipping'] = True
    
        self.params["eval_every"] = 10
        self.params["save_every"] = 100
        self.params["record_MDP_every"] = 100
        self.params["reset_every"] = 1

    
def test(config):
    random.seed(config.params['seed'])
    np.random.seed(config.params['seed'])
    torch.manual_seed(config.params['seed'])
    torch.cuda.manual_seed_all(config.params['seed'])

    use_cuda = torch.cuda.is_available() and not config.params['no_cuda']
    use_saved_model = True
    use_recording = False if config.params['no_record'] else True
    use_communication = False
    use_spatial_arrangement = False

    if use_cuda:
        device = torch.device("cuda:0")
    else:
        device = torch.device("cpu")

    # pretrained_model_path_agent1 = None
    pretrained_model_path_agent2 = config.params['pretrained_model_path_agent2']
    use_fixed_time_horizon = True if config.params['use_fixed_time_horizon'] else False
    num_blocks = config.params['num_blocks']
    time_horizon = config.params['time_horizon']
    iat_avg = config.params['iat_avg']
    buffer_avg = config.params['buffer_avg']
    weight_factor = config.params['weight_factor']
    bay_data_path = config.params['bay_data_path']
    block_data_path = config.params['block_data_path']
    # 인공신경망 관련 파라미터
    embed_dim = config.params['embed_dim']
    num_heads = config.params['num_heads']
    num_HGT_layers = config.params['num_HGT_layers']
    num_actor_layers = config.params['num_actor_layers']
    num_critic_layers = config.params['num_critic_layers']

    # 강화학습 알고리즘 관련 파라미터
    reward_weight = config.params['reward_weight']
    num_episodes = config.params['num_episodes']
    lr = config.params['lr']
    lr_decay = config.params['lr_decay']
    lr_step = config.params['lr_step']
    gamma = config.params['gamma']
    lmbda = config.params['lmbda']
    eps_clip = config.params['eps_clip']
    K_epoch = config.params['K_epoch']
    T_horizon = config.params['T_horizon']
    P_coeff = config.params['P_coeff']
    V_coeff = config.params['V_coeff']
    E_coeff = config.params['E_coeff']
    use_value_clipping = True if config.params['use_value_clipping'] else False


    val_dir = config.params['val_dir']

    config.params['ymd'] = time.strftime('%Y%m%d')
    config.params['hour'] = str(time.localtime().tm_hour)
    config.params['minute'] = str(time.localtime().tm_min)
    config.params['second'] = str(time.localtime().tm_sec)

    file_dir = './output/test/'
    log_dir = file_dir + '/%s_%sh_%sm_%ss/' % (config.params['ymd'],
                                                   config.params['hour'],
                                                   config.params['minute'],
                                                   config.params['second'])
    print('File Stored in:', log_dir)
    if not os.path.exists(log_dir):
        os.makedirs(log_dir)

    with open(log_dir + "test_log.csv", 'w') as f:
        f.write('problem,agent1,agent2,n_repeat,tardiness,load_deviation\n')
    val_paths = os.listdir(val_dir)
    total = 4 * 1 * 20 * 10
    e = 0
    for heuristic_agent1 in ['EDD', 'SPT', 'MDD', 'LST', None]:
    # for heuristic_agent1 in ['EDD', 'SPT', 'MDD', 'LST']:
        for heuristic_agent2 in ['RL',"MNB", "LSR", "LCR", None]:
        # for heuristic_agent2 in [None] :
            algorithm_agent1 = heuristic_agent1
            algorithm_agent2 = heuristic_agent2
            algorithm_agent3 = None

            if use_fixed_time_horizon:
                block_data_src = DataGenerator(
                    block_data_path,
                    bay_data_path,
                    time_horizon=time_horizon,
                    iat_avg=iat_avg,
                    buffer_avg=buffer_avg,
                    weight_factor=weight_factor,
                    fix_time_horizon=True)
            else:
                block_data_src = DataGenerator(
                    block_data_path,
                    bay_data_path,
                    num_blocks=num_blocks,
                    iat_avg=iat_avg,
                    buffer_avg=buffer_avg,
                    weight_factor=weight_factor,
                    fix_time_horizon=False)

            env = Factory(block_data_src,
                          bay_data_path,
                          device=device,
                          agent1=algorithm_agent1,
                          agent2=algorithm_agent2,
                          agent3=algorithm_agent3,
                          reward_weight=reward_weight,
                          use_recording=use_recording,
                          use_communication=use_communication,
                          use_spatial_arrangement=use_spatial_arrangement)

            agent1 = BSHeuristic(algorithm_agent1)

            if algorithm_agent2 == "RL":
                agent2 = Agent2(meta_data=env.meta_data_agent2,
                                state_size=env.state_size_agent2,
                                num_nodes=env.num_nodes_agent2,
                                embed_dim=embed_dim,
                                num_heads=num_heads,
                                num_HGT_layers=num_HGT_layers,
                                num_actor_layers=num_actor_layers,
                                num_critic_layers=num_critic_layers,
                                lr=lr,
                                lr_decay=lr_decay,
                                lr_step=lr_step,
                                gamma=gamma,
                                lmbda=lmbda,
                                eps_clip=eps_clip,
                                K_epoch=K_epoch,
                                P_coeff=P_coeff,
                                V_coeff=V_coeff,
                                E_coeff=E_coeff,
                                use_value_clipping=use_value_clipping,
                                use_parameter_sharing=True,
                                use_communication=use_communication,
                                device=device)
            else:
                agent2 = BAHeuristic(algorithm_agent2)

            if use_spatial_arrangement:
                agent3 = BLHeuristic(algorithm_agent3)
            else:
                agent3 = None

            if use_saved_model:
                if algorithm_agent2 == "RL":
                    checkpoint = torch.load(pretrained_model_path_agent2)
                    agent2.network.load_state_dict(checkpoint['model_state_dict'])
                    agent2.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])

            with torch.no_grad():
                for path in val_paths:
                    for n in range(10):
                        e += 1
                        env = Factory(val_dir + path,
                                      bay_data_path,
                                      device=device,
                                      agent1=agent1.name,
                                      agent2=agent2.name,
                                      agent3=agent3.name if agent3 is not None else None,
                                      use_recording=False,
                                      use_communication=use_communication,
                                      use_spatial_arrangement=use_spatial_arrangement)

                        state_agent1 = env.reset()

                        while True:
                            if env.agent_mode == "agent1":
                                mode = "agent1"
                            elif env.agent_mode == "agent2":
                                mode = "agent2"
                            elif env.agent_mode == "agent3":
                                mode = "agent3"
                            else:
                                raise Exception("Invalid agent mode")

                            if mode == "agent1":
                                if agent1.name == "RL":
                                    action_agent1, _, _ = agent1.get_action(state_agent1)
                                else:
                                    action_agent1 = agent1.act(state_agent1)

                                next_state_agent2, reward, done = env.step(action_agent1)
                            elif mode == "agent2":
                                if agent2.name == "RL":
                                    action_agent2, _, _, _, _ = agent2.get_action(state_agent2)
                                else:
                                    action_agent2 = agent2.act(state_agent2)

                                next_state_agent3, reward, done = env.step(action_agent2)
                            elif mode == "agent3":
                                if use_spatial_arrangement:
                                    action_agent3 = agent3.act(state_agent3)
                                else:
                                    action_agent3 = None
                                next_state_agent1, reward, done = env.step(action_agent3)

                            if mode == "agent1":
                                state_agent2 = next_state_agent2
                            elif mode == "agent2":
                                state_agent3 = next_state_agent3
                            elif mode == "agent3":
                                state_agent1 = next_state_agent1

                            if done:
                                break

                        delay_log = env.monitor.delay_log
                        total_weighted_tardiness = calculate_total_weighted_tardiness(delay_log)

                        working_log = env.monitor.working_log
                        bay_capacity = np.zeros(env.num_bays)
                        for i, row in env.df_bays.iterrows():
                            bay_capacity[int(row["bay_id"])] = row["capacity_h1"] + row["capacity_h2"]
                        average_load_deviation = calculate_average_workload_deviation(working_log, bay_capacity)

                        with open(os.path.join(log_dir, 'test_log.csv'), 'a') as f:
                            # f.write('problem,agent1,agent2,n_repeat,tardiness,load_deviation\n')

                            f.write('%s,%s,%s,%d,%.4f,%.4f\n' % (path,
                                                                 heuristic_agent1,
                                                                 heuristic_agent2,
                                                                 n,
                                                                 total_weighted_tardiness,
                                                                 average_load_deviation))

                        print(e,'/',total,"\t%s\t%s\t%s\tTest %d\ttardiness : %.4f | load deviation : %.4f" % (
                        path, heuristic_agent1, heuristic_agent2, n, total_weighted_tardiness, average_load_deviation))


if __name__ == "__main__":
    config = Config()
    test(config)