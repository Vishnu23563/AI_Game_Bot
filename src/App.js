import React, { useState, useEffect, useRef, useMemo } from 'react';
import * as tf from '@tensorflow/tfjs';

/* ---------------- Rock Paper Scissors with Real-Time ML ---------------- */
function RockPaperScissorsML() {
  const choices = useMemo(() => ['Rock', 'Paper', 'Scissors'], []);
  const emoji = { Rock: '✊', Paper: '🖐', Scissors: '✌️' };
  const windowSize = 5;
  const [userChoice, setUserChoice] = useState('');
  const [botChoice, setBotChoice] = useState('');
  const [result, setResult] = useState('');
  const historyRef = useRef([]);
  const inputsRef = useRef([]);
  const labelsRef = useRef([]);
  const modelRef = useRef(null);
  const isTrainingRef = useRef(false);

  function oneHotMove(move) {
    const arr = [0, 0, 0];
    const idx = choices.indexOf(move);
    if (idx >= 0) arr[idx] = 1;
    return arr;
  }

  function padWindow(arr) {
    const padded = [];
    const need = Math.max(0, windowSize - arr.length);
    for (let i = 0; i < need; i++) padded.push([0, 0, 0]);
    for (let i = Math.max(0, arr.length - windowSize); i < arr.length; i++) padded.push(oneHotMove(arr[i]));
    return padded.flat();
  }

  function buildModel() {
    const model = tf.sequential();
    model.add(tf.layers.dense({ inputShape: [windowSize * 3], units: 32, activation: 'relu' }));
    model.add(tf.layers.dense({ units: 32, activation: 'relu' }));
    model.add(tf.layers.dense({ units: 3, activation: 'softmax' }));
    model.compile({ optimizer: tf.train.adam(0.01), loss: 'categoricalCrossentropy' });
    return model;
  }

  useEffect(() => {
    modelRef.current = buildModel();
    return () => {
      if (modelRef.current) modelRef.current.dispose();
    };
  }, []);

  async function trainStep() {
    if (isTrainingRef.current) return;
    const inputs = inputsRef.current;
    const labels = labelsRef.current;
    if (inputs.length < 8) return;
    isTrainingRef.current = true;
    try {
      const xs = tf.tensor2d(inputs);
      const ys = tf.tensor2d(labels);
      await modelRef.current.fit(xs, ys, { epochs: 12, batchSize: Math.min(32, inputs.length), shuffle: true });
      xs.dispose();
      ys.dispose();
    } catch (e) {}
    isTrainingRef.current = false;
  }

  async function predictUserNext() {
    const hist = historyRef.current;
    if (!modelRef.current || hist.length < 1) return null;
    const input = padWindow(hist);
    const tensor = tf.tensor2d([input]);
    const pred = modelRef.current.predict(tensor);
    const data = await pred.data();
    tensor.dispose();
    pred.dispose();
    const idx = data[0] > data[1] ? (data[0] > data[2] ? 0 : 2) : (data[1] > data[2] ? 1 : 2);
    return choices[idx];
  }

  function counterMove(predicted) {
    if (!predicted) return choices[Math.floor(Math.random() * 3)];
    if (predicted === 'Rock') return 'Paper';
    if (predicted === 'Paper') return 'Scissors';
    return 'Rock';
  }

  const playGame = async (choice) => {
    setUserChoice(choice);
    const hist = historyRef.current;
    hist.push(choice);
    historyRef.current = hist.slice(-200);

    const inputWindow = padWindow(hist.slice(0, hist.length - 1));
    if (hist.length >= 2) {
      inputsRef.current.push(inputWindow);
      labelsRef.current.push(oneHotMove(choice));
      if (inputsRef.current.length > 1000) {
        inputsRef.current.shift();
        labelsRef.current.shift();
      }
    }

    const predicted = await predictUserNext();
    const bot = counterMove(predicted);
    setBotChoice(bot);

    if (choice === bot) setResult('Draw!');
    else if ((choice === 'Rock' && bot === 'Scissors') || (choice === 'Paper' && bot === 'Rock') || (choice === 'Scissors' && bot === 'Paper')) setResult('You win!');
    else setResult('Bot wins!');

    trainStep();
  };

  return (
    <div style={{ background: '#1e293b', borderRadius: 12, padding: 30, color: '#fff', maxWidth: 480, margin: '40px auto', textAlign: 'center' }}>
      <h2 style={{ fontSize: 24, marginBottom: 16 }}>✊🖐✌ Rock Paper Scissors (Real ML)</h2>
      <div style={{ display: 'flex', justifyContent: 'center', gap: 18, marginBottom: 20 }}>
        {choices.map(c => (
          <button key={c} onClick={() => playGame(c)} style={{ width: 100, height: 100, borderRadius: 12, border: 'none', fontSize: 28, cursor: 'pointer', background: 'rgba(255,255,255,0.08)', color: '#fff' }}>
            <div>{emoji[c]}</div>
            <div style={{ fontSize: 14, marginTop: 6 }}>{c}</div>
          </button>
        ))}
      </div>
      {userChoice && (
        <div style={{ background: 'rgba(255,255,255,0.08)', padding: 14, borderRadius: 10 }}>
          <div><strong>You:</strong> {emoji[userChoice]} {userChoice}</div>
          <div><strong>Bot:</strong> {emoji[botChoice]} {botChoice}</div>
          <div style={{ marginTop: 8, fontWeight: '700', color: result === 'You win!' ? '#22c55e' : result === 'Bot wins!' ? '#fbbf24' : '#fff' }}>{result}</div>
        </div>
      )}
      <div style={{ marginTop: 18, fontSize: 12, opacity: 0.85 }}>
        Training samples: {inputsRef.current.length}
      </div>
    </div>
  );
}

/* ---------------- Tic Tac Toe Smart Bot ---------------- */
function TicTacToe() {
  const emptyBoard = Array(9).fill(null);
  const [board, setBoard] = useState(emptyBoard);
  const [isUserTurn, setIsUserTurn] = useState(true);
  const [winner, setWinner] = useState(null);

  const checkWinner = (brd) => {
    const lines = [[0,1,2],[3,4,5],[6,7,8],[0,3,6],[1,4,7],[2,5,8],[0,4,8],[2,4,6]];
    for (let [a,b,c] of lines) {
      if (brd[a] && brd[a] === brd[b] && brd[a] === brd[c]) return brd[a];
    }
    if (brd.every(cell => cell)) return 'Draw';
    return null;
  };

  const handleClick = (idx) => {
    if (!isUserTurn || board[idx] || winner) return;
    const newBoard = board.slice();
    newBoard[idx] = 'X';
    const win = checkWinner(newBoard);
    setBoard(newBoard);
    setWinner(win);
    setIsUserTurn(false);
  };

  useEffect(() => {
    const findBestMove = (brd) => {
      const empty = brd.map((val, idx) => val ? null : idx).filter(i => i !== null);
      for (let idx of empty) {
        const newBrd = [...brd];
        newBrd[idx] = 'O';
        if (checkWinner(newBrd) === 'O') return idx;
      }
      for (let idx of empty) {
        const newBrd = [...brd];
        newBrd[idx] = 'X';
        if (checkWinner(newBrd) === 'X') return idx;
      }
      return empty[Math.floor(Math.random() * empty.length)];
    };

    if (!isUserTurn && !winner) {
      const move = findBestMove(board);
      const newBoard = board.slice();
      newBoard[move] = 'O';
      const win = checkWinner(newBoard);
      setTimeout(() => {
        setBoard(newBoard);
        setWinner(win);
        setIsUserTurn(true);
      }, 400);
    }
  }, [isUserTurn, board, winner]);

  const reset = () => {
    setBoard(emptyBoard);
    setIsUserTurn(true);
    setWinner(null);
  };

  return (
    <div style={{ textAlign: 'center', marginTop: 40 }}>
      <h2>⭕❌ Tic Tac Toe (Smart Bot)</h2>
      <div style={{ display: 'grid', gridTemplateColumns: 'repeat(3, 80px)', gap: '8px', justifyContent: 'center', margin: '20px auto' }}>
        {board.map((cell, idx) => (
          <button key={idx} onClick={() => handleClick(idx)} style={{ width: 80, height: 80, fontSize: '2rem', background: '#fff', border: '2px solid #0ea5e9', borderRadius: '8px', cursor: cell || winner ? 'not-allowed' : 'pointer' }}>
            {cell}
          </button>
        ))}
      </div>
      <p>
        {winner ? (winner === 'Draw' ? "It's a draw!" : winner === 'X' ? 'You win!' : 'Bot wins!') : (isUserTurn ? 'Your turn (X)' : "Bot's turn (O)")}
      </p>
      <button onClick={reset} style={{ padding: '0.5rem 1.5rem', borderRadius: '8px', border: 'none', background: '#0ea5e9', color: 'white', fontWeight: 'bold', cursor: 'pointer', marginTop: '10px' }}>
        Restart
      </button>
    </div>
  );
}

/* ---------------- Home + Main App ---------------- */
function Home({ onSelectGame }) {
  return (
    <div style={{ display: 'flex', flexDirection: 'column', alignItems: 'center', justifyContent: 'center', minHeight: '80vh', background: 'linear-gradient(135deg, #1e293b 0%, #1e293b 100%)', color: 'white', borderRadius: '20px', padding: '40px', margin: '40px' }}>
      <h1 style={{ fontSize: '2.5rem', fontWeight: 'bold', marginBottom: '1rem' }}>🤖 AI Game Bot</h1>
      <p style={{ fontSize: '1.2rem', marginBottom: '2rem', textAlign: 'center' }}>Choose a game to play against AI</p>
      <div style={{ display: 'flex', gap: '2rem' }}>
        <button onClick={() => onSelectGame('ttt')} style={{ padding: '1rem 2rem', fontSize: '1.2rem', borderRadius: '12px', border: 'none', background: '#303447ff', color: 'white', fontWeight: 'bold', cursor: 'pointer' }}>⭕❌ Tic Tac Toe</button>
        <button onClick={() => onSelectGame('rps')} style={{ padding: '1rem 2rem', fontSize: '1.2rem', borderRadius: '12px', border: 'none', background: '#303447ff', color: 'white', fontWeight: 'bold', cursor: 'pointer' }}>✊🖐✌ Rock Paper Scissors</button>
      </div>
    </div>
  );
}

function App() {
  const [selectedGame, setSelectedGame] = useState('');

  return (
    <div style={{ fontFamily: 'Segoe UI, Arial, sans-serif', minHeight: '100vh', background: '#f4f6fb' }}>
      {selectedGame === '' && <Home onSelectGame={setSelectedGame} />}
      {selectedGame === 'rps' && <RockPaperScissorsML />}
      {selectedGame === 'ttt' && <TicTacToe />}
      {selectedGame !== '' && (
        <div style={{ position: 'fixed', top: 20, right: 20 }}>
          <button onClick={() => setSelectedGame('')} style={{ background: '#111', color: 'white', border: 'none', borderRadius: '8px', padding: '0.5rem 1rem', cursor: 'pointer' }}>⬅ Home</button>
        </div>
      )}
    </div>
  );
}

export default App;
