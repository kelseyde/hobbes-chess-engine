use crate::board::movegen::All;
use crate::board::moves::{Move, MoveList};
use crate::board::observer::NullBoardObserver;
use crate::board::side::Side::{Black, White};
use crate::board::Board;
use crate::evaluation::stats;
use crate::search::engine::{Engine, MAX_THREADS};
#[cfg(feature = "tuning")]
use crate::search::parameters::{
    list_array_params, list_params, print_array_params_ob, print_params_ob, set_array_param,
    set_param,
};
use crate::search::thread::ThreadData;
use crate::search::time::SearchLimits;
use crate::search::tt::TTFlag;
use crate::search::tt::TTFlag::{Exact, Lower, Upper};
use crate::search::{score, tt};
use crate::tools::bench::bench;
use crate::tools::datagen::generate_random_openings;
use crate::tools::perft::perft;
use crate::tools::scale::compute_net_scale;
use crate::tools::{fen, pretty, wdl};
use crate::VERSION;
use std::io;
use std::path::Path;
use std::time::Instant;

pub struct UCI {
    pub board: Board,
    pub engine: Engine,
    pub frc: bool,
}

impl Default for UCI {
    fn default() -> Self {
        Self::new()
    }
}

impl UCI {
    pub fn new() -> UCI {
        UCI {
            board: Board::new(),
            engine: Engine::new(),
            frc: false,
        }
    }

    pub fn run(&mut self, args: &[String]) {
        if args.len() > 1 && args[1] == "bench" {
            println!("Running benchmark...");
            self.handle_bench();
            return;
        }
        if args.len() > 1 && args[1].contains("genfens") {
            let tokens = self.split_args(args[1].clone());
            self.handle_genfens(tokens);
            return;
        }

        pretty::print_uci_info();

        loop {
            let mut line = String::new();
            io::stdin()
                .read_line(&mut line)
                .expect("info error failed to parse command");
            let tokens = self.split_args(line.clone());

            self.engine.try_reclaim();

            if let Some(command) = line.split_ascii_whitespace().next() {
                // If a search is running, only 'stop', 'quit', and 'isready' are handled.
                // All other commands are ignored until the search finishes.
                match command {
                    "stop" => self.handle_stop(),
                    "quit" => self.handle_quit(),
                    "isready" => self.handle_isready(),
                    _ => {
                        self.sync();
                        match command {
                            "uci" => self.handle_uci(),
                            "setoption" => self.handle_setoption(tokens),
                            "ucinewgame" => self.handle_ucinewgame(),
                            "bench" => self.handle_bench(),
                            "position" => self.handle_position(tokens),
                            "go" => self.handle_go(tokens),
                            "fen" => self.handle_fen(),
                            "eval" => self.handle_eval(),
                            "eval_stats" => self.handle_eval_stats(tokens),
                            "perft" => self.handle_perft(tokens),
                            "genfens" => self.handle_genfens(tokens),
                            "scale" => self.handle_scale(tokens),
                            "help" => self.handle_help(),
                            #[cfg(feature = "tuning")]
                            "params" => {
                                print_params_ob();
                                print_array_params_ob();
                            }
                            _ => println!("info error: unknown command"),
                        }
                    }
                }
            } else {
                continue;
            }
        }
    }

    fn handle_uci(&self) {
        println!("id name Hobbes {}", VERSION);
        println!("id author Dan Kelsey");
        println!(
            "option name Threads type spin default 1 min 1 max {}",
            MAX_THREADS
        );
        println!(
            "option name Hash type spin default {} min 1 max 65536",
            tt::DEFAULT_TT_SIZE
        );
        println!(
            "option name UCI_Chess960 type check default {}",
            self.board.is_frc()
        );
        println!("option name Minimal type check default false");
        println!("option name UseSoftNodes type check default false");
        println!("option name NormaliseEval type check default true");
        println!("option name UCI_ShowWDL type check default true");
        #[cfg(feature = "tuning")]
        {
            list_params();
            list_array_params();
        }
        println!("uciok");
    }

    fn handle_isready(&self) {
        println!("readyok");
    }

    fn handle_setoption(&mut self, tokens: Vec<String>) {
        let tokens: Vec<String> = tokens.iter().map(|s| s.to_lowercase()).collect();
        let tokens: Vec<&str> = tokens.iter().map(|s| s.as_str()).collect();

        match tokens.as_slice() {
            ["setoption", "name", "hash", "value", size_str] => self.set_hash_size(size_str),
            ["setoption", "name", "threads", "value", n_str] => self.set_threads(n_str),
            ["setoption", "name", "uci_chess960", "value", bool_str] => {
                self.set_chess_960(bool_str)
            }
            ["setoption", "name", "minimal", "value", bool_str] => self.set_minimal(bool_str),
            ["setoption", "name", "usesoftnodes", "value", bool_str] => {
                self.set_use_soft_nodes(bool_str)
            }
            ["setoption", "name", "normaliseeval", "value", bool_str] => {
                self.set_normalise_eval(bool_str)
            }
            ["setoption", "name", "uci_showwdl", "value", bool_str] => self.set_show_wdl(bool_str),
            #[cfg(feature = "tuning")]
            ["setoption", "name", name, "value", value_str] => self.set_tunable(name, *value_str),
            _ => println!("info error unknown option"),
        }
    }

    fn set_normalise_eval(&mut self, bool_str: &str) {
        let value = match bool_str {
            "true" => true,
            "false" => false,
            _ => {
                println!("info error: invalid value '{}'", bool_str);
                return;
            }
        };
        self.engine.set_normalise_eval(value);
        println!("info string NormaliseEval {}", value);
    }

    fn set_hash_size(&mut self, value_str: &str) {
        let value: usize = match value_str.parse() {
            Ok(v) => v,
            Err(_) => {
                println!("info error: invalid value '{}'", value_str);
                return;
            }
        };
        self.engine.set_hash(value);
        println!("info string Hash {}", value);
    }

    fn set_threads(&mut self, value_str: &str) {
        match value_str.parse::<usize>() {
            Ok(n) if n >= 1 => {
                self.engine.set_threads(n);
                println!("info string Threads {}", self.engine.num_threads());
            }
            _ => println!("info error: invalid value '{}'", value_str),
        }
    }

    fn set_chess_960(&mut self, bool_str: &str) {
        let value = match bool_str {
            "true" => true,
            "false" => false,
            _ => {
                println!("info error: invalid value '{}'", bool_str);
                return;
            }
        };
        self.frc = value;
        self.board.set_frc(value);
        println!("info string Chess960 {}", value);
    }

    fn set_minimal(&mut self, bool_str: &str) {
        let value = match bool_str {
            "true" => true,
            "false" => false,
            _ => {
                println!("info error: invalid value '{}'", bool_str);
                return;
            }
        };
        self.engine.set_minimal_output(value);
        println!("info string Minimal {}", value);
    }

    fn set_use_soft_nodes(&mut self, bool_str: &str) {
        let value = match bool_str {
            "true" => true,
            "false" => false,
            _ => {
                println!("info error: invalid value '{}'", bool_str);
                return;
            }
        };
        self.engine.set_use_soft_nodes(value);
        println!("info string UseSoftNodes {}", value);
    }

    fn set_show_wdl(&mut self, bool_str: &str) {
        let value = match bool_str {
            "true" => true,
            "false" => false,
            _ => {
                println!("info error: invalid value '{}'", bool_str);
                return;
            }
        };
        self.engine.set_show_wdl(value);
        println!("info string UCI_ShowWDL {}", value);
    }

    #[cfg(feature = "tuning")]
    fn set_tunable(&self, name: &str, value_str: &str) {
        let value: i32 = match value_str.parse() {
            Ok(v) => v,
            Err(_) => {
                println!("info error: invalid value '{}'", value_str);
                return;
            }
        };
        if !set_array_param(name, value) {
            set_param(name, value);
        }
    }

    fn handle_ucinewgame(&mut self) {
        self.engine.new_game();
    }

    fn handle_bench(&mut self) {
        bench(self.engine.td_mut());
    }

    fn handle_position(&mut self, tokens: Vec<String>) {
        if tokens.len() < 2 {
            println!("info error: missing position command");
            return;
        }

        let fen = match tokens[1].as_str() {
            "startpos" => fen::STARTPOS.to_string(),
            "fen" => tokens
                .iter()
                .skip(2)
                .take_while(|&token| token != "moves")
                .map(|s| s.as_str())
                .collect::<Vec<&str>>()
                .join(" "), // Returns owned String
            _ => {
                println!("info error: invalid position command");
                return;
            }
        };

        self.board = match Board::from_fen(&fen) {
            Ok(board) => board,
            Err(e) => {
                println!("info error invalid fen: {}", e);
                return;
            }
        };
        self.board.set_frc(self.frc);

        let moves: Vec<Move> = if let Some(index) = tokens.iter().position(|x| x == "moves") {
            tokens
                .iter()
                .skip(index + 1)
                .map(|m| Move::parse_uci(m))
                .collect()
        } else {
            Vec::new()
        };

        let start_hash = self.board.hash();
        let td = self.engine.td_mut();
        td.keys.clear();
        td.root_ply = 0;
        td.keys.push(start_hash);

        for m in &moves {
            let mut legal_moves = MoveList::new();
            self.board.gen_moves::<All>(&mut legal_moves);
            let legal = legal_moves.iter().map(|e| e.mv).find(|lm| lm.matches(m));
            match legal {
                Some(m) => {
                    self.board.make(&m, &mut NullBoardObserver);
                    let hash = self.board.hash();
                    let td = self.engine.td_mut();
                    td.keys.push(hash);
                    td.root_ply += 1;
                }
                None => println!("info error: illegal move {}", m.to_uci()),
            }
        }
    }

    fn handle_go(&mut self, tokens: Vec<String>) {
        let use_soft_nodes = self.engine.use_soft_nodes();

        let mut nodes = if tokens.contains(&String::from("nodes")) && !use_soft_nodes {
            match self.parse_uint(&tokens, "nodes") {
                Ok(nodes) => Some(nodes),
                Err(_) => {
                    println!("info error: nodes is not a valid number");
                    return;
                }
            }
        } else {
            None
        };

        let movetime = if tokens.contains(&String::from("movetime")) {
            match self.parse_uint(&tokens, "movetime") {
                Ok(movetime) => Some(movetime),
                Err(_) => {
                    println!("info error: movetime is not a valid number");
                    Some(500)
                }
            }
        } else {
            None
        };

        let fischer =
            if tokens.contains(&String::from("wtime")) || tokens.contains(&String::from("btime")) {
                let wtime = self.parse_uint(&tokens, "wtime").unwrap_or_else(|_| {
                    println!("info error: wtime is not a valid number");
                    500
                });

                let btime = self.parse_uint(&tokens, "btime").unwrap_or_else(|_| {
                    println!("info error: btime is not a valid number");
                    500
                });

                let winc = self.parse_uint(&tokens, "winc").unwrap_or_else(|_| {
                    println!("info error: winc is not a valid number");
                    0
                });

                let binc = self.parse_uint(&tokens, "binc").unwrap_or_else(|_| {
                    println!("info error: binc is not a valid number");
                    0
                });

                let (time, inc) = match self.board.stm {
                    White => (wtime, winc),
                    Black => (btime, binc),
                };

                Some((time, inc))
            } else {
                None
            };

        let softnodes = if tokens.contains(&String::from("softnodes")) {
            match self.parse_uint(&tokens, "softnodes") {
                Ok(softnodes) => Some(softnodes),
                Err(_) => {
                    println!("info error: softnodes is not a valid number");
                    return;
                }
            }
        } else if tokens.contains(&String::from("nodes")) && use_soft_nodes {
            match self.parse_uint(&tokens, "nodes") {
                Ok(nodes) => Some(nodes),
                Err(_) => {
                    println!("info error: nodes is not a valid number");
                    return;
                }
            }
        } else {
            None
        };

        let depth = if tokens.contains(&String::from("depth")) {
            match self.parse_uint(&tokens, "depth") {
                Ok(depth) => Some(depth),
                Err(_) => {
                    println!("info error: depth is not a valid number");
                    return;
                }
            }
        } else {
            None
        };

        if let Some(soft_nodes) = softnodes {
            if nodes.is_none() {
                // When doing a soft-nodes search, always ensure a hard node limit is set.
                nodes = Some(soft_nodes * 10);
            }
        }

        let mut limits = SearchLimits::new(
            fischer,
            movetime,
            softnodes,
            nodes,
            depth,
            self.board.fm as usize,
        );
        limits.search_moves = match self.parse_search_moves(&tokens) {
            Ok(moves) => moves,
            Err(error) => {
                println!("{}", error);
                return;
            }
        };
        if limits.search_moves.as_ref().is_some_and(Vec::is_empty) {
            println!("bestmove 0000");
            return;
        }
        self.engine.go(self.board, limits);
    }

    fn parse_search_moves(&self, tokens: &[String]) -> Result<Option<Vec<Move>>, String> {
        let Some(index) = tokens.iter().position(|token| token == "searchmoves") else {
            return Ok(None);
        };
        let mut legal_moves = MoveList::new();
        self.board.gen_moves::<All>(&mut legal_moves);
        let mut moves = Vec::new();
        for token in tokens.iter().skip(index + 1).take_while(|token| {
            !matches!(
                token.as_str(),
                "searchmoves"
                    | "ponder"
                    | "wtime"
                    | "btime"
                    | "winc"
                    | "binc"
                    | "movestogo"
                    | "depth"
                    | "nodes"
                    | "mate"
                    | "movetime"
                    | "infinite"
                    | "softnodes"
            )
        }) {
            let Some(mv) = legal_moves
                .iter()
                .map(|entry| entry.mv)
                .find(|mv| mv.to_uci() == *token)
            else {
                return Err(format!("info error: illegal searchmove {}", token));
            };
            moves.push(mv);
        }
        Ok(Some(moves))
    }

    fn sync(&mut self) {
        if self.engine.searching() {
            self.engine.stop();
            self.engine.join();
        }
    }

    fn handle_stop(&mut self) {
        self.engine.stop();
    }

    fn handle_eval(&mut self) {
        let eval = self.engine.eval(self.board);
        println!("{}", eval);
    }

    fn handle_eval_stats(&mut self, tokens: Vec<String>) {
        if tokens.len() < 2 {
            println!("info error: missing input file argument");
            return;
        }
        stats::eval_stats(self.engine.td_mut(), Path::new(&tokens[1]));
    }

    fn handle_fen(&self) {
        println!("{}", self.board.to_fen());
    }

    fn handle_perft(&self, tokens: Vec<String>) {
        if tokens.len() < 2 {
            println!("info error: missing depth argument");
            return;
        }

        let depth = match tokens[1].parse::<u8>() {
            Ok(d) => d,
            Err(_) => {
                println!("info error: depth argument is not a valid number");
                return;
            }
        };

        let bulk = match tokens.get(2).map(|s| s.as_str()) {
            Some("false") => false,
            Some("true") | None => true,
            Some(other) => {
                println!(
                    "info error: bulk argument '{}' is not a valid boolean",
                    other
                );
                return;
            }
        };

        let t = Instant::now();
        let n = if bulk {
            perft::<true>(&self.board, depth)
        } else {
            perft::<false>(&self.board, depth)
        };
        let d = t.elapsed();
        let mnps = (n as f64) / d.as_secs_f64() / 1e6;
        println!("info nodes: {n}");
        println!("info {d:.2?} ({mnps:.2}Mnps)\n");
    }

    /// Handle genfens command, an OpenBench utility that generates random openings from a seed to
    /// be used in an OB datagen workload.
    fn handle_genfens(&mut self, tokens: Vec<String>) {
        let count = self.parse_uint(&tokens, "genfens").unwrap_or({
            println!("info error: count is not a valid number");
            0
        }) as usize;

        let seed = self.parse_uint(&tokens, "seed").unwrap_or({
            println!("info error: seed is not a valid number");
            0
        });

        let random_moves = self.parse_uint(&tokens, "random_moves").unwrap_or(8) as usize;

        let dfrc = self.parse_bool(&tokens, "dfrc", false).unwrap_or_else(|_| {
            println!("info error: dfrc is not a valid boolean");
            false
        });
        for opening in
            generate_random_openings(self.engine.td_mut(), count, seed, random_moves, dfrc)
        {
            println!("info string genfens {}", opening);
        }
    }

    /// Handle scale command, a utility that computes statistics for the evaluation of the current net
    /// and compares it to a benchmark net that search has been tuned against.
    fn handle_scale(&self, tokens: Vec<String>) {
        if tokens.len() != 2 {
            println!("info error: missing dataset argument");
            return;
        }

        let dataset = tokens[1].as_str();
        compute_net_scale(dataset);
    }

    fn handle_help(&self) {
        println!("the following commands are available:");
        println!("uci         -- print engine info");
        println!("isready     -- check if engine is ready");
        println!("setoption   -- set engine options");
        println!("ucinewgame  -- clear the board and set up a new game");
        println!("position    -- set up the board position");
        println!("go          -- start searching for the best move");
        println!("stop        -- stop searching and return the best move");
        println!("eval        -- evaluate the current position");
        println!("perft       -- run perft on the current position");
        println!("quit        -- exit the application");
    }

    fn handle_quit(&mut self) {
        self.engine.stop();
        self.engine.join();
        std::process::exit(0);
    }

    fn parse_uint(&self, tokens: &[String], name: &str) -> Result<u64, String> {
        match tokens.iter().position(|x| x == name) {
            Some(index) => match tokens.get(index + 1) {
                Some(value) => match value.parse::<u64>() {
                    Ok(num) => Ok(num),
                    Err(_) => Err(format!("info error: {} is not a valid number", name)),
                },
                None => Err(format!("info error: {} is missing a value", name)),
            },
            None => Err(format!("info error: {} is missing", name)),
        }
    }

    fn parse_bool(&self, tokens: &[String], name: &str, default: bool) -> Result<bool, String> {
        match tokens.iter().position(|x| x == name) {
            Some(index) => match tokens.get(index + 1) {
                Some(value) => match value.as_str() {
                    "true" => Ok(true),
                    "false" => Ok(false),
                    _ => Err(format!("info error: {} is not a valid boolean", name)),
                },
                None => Err(format!("info error: {} is missing a value", name)),
            },
            None => Ok(default),
        }
    }

    fn split_args(&self, args_str: String) -> Vec<String> {
        args_str
            .split_whitespace()
            .map(|v| v.trim().to_string())
            .collect()
    }
}

pub fn print_search_info(
    td: &mut ThreadData,
    board: &Board,
    score: i32,
    bound: TTFlag,
    force: bool,
) {
    // Don't print info if we're not in the main thread, or the UCI option Minimal is enabled, and
    // we're not printing the final line of the search.
    if !td.main || (td.minimal_output && !force) {
        return;
    }
    let depth = td.depth;
    let seldepth = td.seldepth;
    let nodes = td.nodes();
    let time = td.start_time.elapsed().as_millis();
    let nps = if time > 0 && nodes > 0 {
        (nodes as u128 / time) * 1000
    } else {
        0
    };
    let material = board.classical_material();
    let wdl = if td.show_wdl {
        let (w, l) = wdl::model(score, material);
        let d = 1000 - w - l;
        format!("wdl {} {} {} ", w, d, l)
    } else {
        String::new()
    };
    let normalised_score = if td.normalise_eval {
        wdl::normalise(score, material)
    } else {
        score
    };
    let hashfull = td.tt().fill();
    let bound = match bound {
        Lower => " lowerbound",
        Upper => " upperbound",
        _ => "",
    };
    print!(
        "info depth {} seldepth {} score {}{} {}nodes {} time {} nps {} hashfull {} pv",
        depth,
        seldepth,
        score::format_score(normalised_score),
        bound,
        wdl,
        nodes,
        time,
        nps,
        hashfull
    );
    for mv in td.pv.line().iter().take(24) {
        print!(" {}", mv.to_uci());
    }
    println!();
}

pub fn handle_one_legal_move(
    board: &Board,
    td: &mut ThreadData,
    root_moves: &MoveList,
) -> (Move, i32) {
    let mv = root_moves.get(0).unwrap().mv;
    let static_eval = td.nnue.evaluate(board);
    td.depth = 1;
    td.best_move = mv;
    td.best_score = static_eval;
    td.pv.clear(1);
    td.pv.update(0, mv);
    print_search_info(td, board, static_eval, Exact, true);
    (td.best_move, td.best_score)
}

pub fn handle_no_legal_moves(board: &Board, td: &mut ThreadData) -> (Move, i32) {
    println!("info error no legal moves");
    let in_check = board.threats.contains(board.our_king_sq());
    let score = if in_check { -score::MATE } else { score::DRAW };
    td.best_move = Move::NONE;
    td.best_score = score;
    (td.best_move, td.best_score)
}
