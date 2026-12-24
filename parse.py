def parser_add_main_args(parser):
    # dataset and evaluation
    parser.add_argument('--dataset', type=str, default='actor')
    parser.add_argument('--data_dir', type=str, default='./data/')
    parser.add_argument('--device', type=str, default='cuda',
                        help='which gpu to use if any (default: 0)')
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--cpu', action='store_true')
    parser.add_argument('--epochs', type=int, default=1000)
    parser.add_argument('--runs', type=int, default=1,
                        help='number of distinct runs')
    parser.add_argument('--train_prop', type=float, default=0.5,
                        help='training label proportion')
    parser.add_argument('--valid_prop', type=float, default=0.25,
                        help='validation label proportion')
    parser.add_argument('--rand_split', action='store_true',
                        help='use random splits')
    parser.add_argument('--rand_split_class', action='store_true',
                        help='use random splits with a fixed number of labeled nodes for each class')
    
    parser.add_argument('--label_num_per_class', type=int, default=20,
                        help='labeled nodes per class(randomly selected)')
    parser.add_argument('--valid_num', type=int, default=500,
                        help='Total number of validation')
    parser.add_argument('--test_num', type=int, default=1000,
                        help='Total number of test')
    
    parser.add_argument('--metric', type=str, default='f1', choices=['acc', 'rocauc','f1'],
                        help='evaluation metric')
    parser.add_argument('--hidden_channels', type=int, default=512)
    parser.add_argument('--num_layers', type=int, default=3)
    parser.add_argument('--emb_dim', type=int, default=32)
    parser.add_argument('--batch_size', type=int, default=4192)
    parser.add_argument('--min_q', type=float, default=.3)
    parser.add_argument('--del_q', type=float, default=0.1)
    parser.add_argument('--eval_batch', action='store_true',
                    help='Use batched evaluation (mini-batch) instead of full-batch.')

    # Neighbor features (NF): a switch, no value.
    #   --NF            -> NF on (value is always 1.0: all NF dims kept)
    #   (omitted)       -> NF off
    #parser.add_argument('--NF', action='store_const', const=1.0, default=0.0,
    #                    help='Neighbor features on (switch, no value).')
    
    parser.add_argument('--NF', type=float, nargs='?', const=1.0, default=0.0,
                    help='Neighbor features. --NF = keep all NF dims (1.0); '
                         '--NF 0.8 = keep top 80%% by ATLAS-FR; omit = NF off.')

    parser.add_argument('--NF_hops', type=int, default=1,
                        help='Hops of neighbor aggregation for undirected NF (ignored with --dir: 1 hop).')
    parser.add_argument('--NF_norm', type=str, default='sum', choices=['sum', 'row'],
                        help="NF aggregation, with or without --dir: 'sum' = A X (used for the reported results), "
                             "'row' = D^-1 A X (neighbor mean, Eq. 7 in the paper).")
    # ATLAS-FR on community-embedding dims
    parser.add_argument('--CFR', type=float, default=1.0,
                        help='ATLAS-FR keep ratio (tau) for community-embedding dims, in (0,1]. '
                             '1.0 = no reduction.')
    parser.add_argument('--LPF', type=int, default=-1,
                     help='LPF level (int). Enabled if > 0; set 0/-1 to disable.')
    # Directional extension T_alpha (for directed graphs, e.g. arxiv-year, snap-patents).
    # With --dir, --NF and --LPF use alpha*A_in(.)W_in + (1-alpha)*A_out(.)W_out instead of
    # the undirected operator (NF: 1 hop, --NF_norm; LPF: --LPF hops, row-normalized).
    parser.add_argument('--dir', action='store_true',
                        help='Directed graph: --NF / --LPF use the gated A_in / A_out operator.')
    parser.add_argument('--dir_init_alpha', type=float, default=0.5,
                        help='Initial gate value alpha in (0,1).')
    parser.add_argument('--dir_dropout', type=float, default=0.0,
                        help='Dropout on the directional branch outputs.')
    # MLP head
    parser.add_argument('--model', dest='head', type=str, default='flat', choices=['flat', 'channel'],
                        help="'flat' = one concatenated input (paper, Sec. 4); "
                             "'channel' = per-channel projections + channel weights + skip from X (dirlpf.py).")
    parser.add_argument('--channel_hidden', type=int, default=64,
                        help='Per-channel projection width for --model channel.')
    # training
    parser.add_argument('--lr', type=float, default=0.0001)
    parser.add_argument('--weight_decay', type=float, default=5e-4)# 5e-4
    parser.add_argument('--dropout', type=float, default=0.5)
    # display and utility
    parser.add_argument('--display_step', type=int,
                        default=1, help='how often to print')
    parser.add_argument('--save_model', action='store_true', help='whether to save model')
    parser.add_argument('--model_dir', type=str, default='./model/', help='where to save model')


    parser.add_argument('--res', type=str, default='none',
                        help="Louvain resolutions, e.g. --res '1.0 2.0'; "
                             "'none' = adaptive search; omit = no community features")
